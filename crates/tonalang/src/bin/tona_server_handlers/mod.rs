pub mod agent_routes;
pub mod blobs;
pub mod cli;
pub mod command_guard;
pub mod http_router;
pub mod lan_sync_bridge;
pub mod requests;
pub mod responses;
pub mod static_and_auth;

use std::path::Path;

pub use agent_routes::*;
use axum::{http::HeaderMap, response::Response};
pub use blobs::*;
pub use cli::*;
pub use command_guard::{
    is_read_only_bridge_command, is_server_render_guard_rejection, sanitize_server_bridge_command,
};
pub use http_router::{
    HTTP_QUEUE_CAPACITY, HTTP_WORKER_THREADS, ServerWorkerState, handle_axum_request,
};
pub use lan_sync_bridge::{LanSyncBridgeHandle, LanSyncUpdateRequest};
pub use requests::*;
pub use responses::*;
pub use static_and_auth::*;
pub use tonalang::server_hardening::{
    DEFAULT_SERVER_RENDER_DURATION_SECS, DEFAULT_SERVER_SESSION_ID, STATUS_FORBIDDEN,
    ServerSecurityConfig, ServerSessionSlot, SessionInstanceRegistry,
    validate_server_render_duration_secs, with_server_plugin_sandbox,
};
use tonalang::{
    agent_tools::{SharedRoomAgentPolicy, with_proposal_only_workspace_tools},
    collab::SessionRole,
    completion::get_completions,
};

const EMPTY_RENDER_SENTINEL_VS: &str = "// empty\n";

fn handle_tona_bridge_command(
    mut cmd: tonalang::ffi::StudioBridgeRequest,
    slot: &ServerSessionSlot,
    auth: &BridgeCommandAuth<'_>,
    ctx: &AgentHttpContext<'_>,
) -> Response {
    if let Err((status, msg)) = sanitize_server_bridge_command(&mut cmd, slot, ctx.endpoint_policy)
    {
        let status_label = if status == STATUS_FORBIDDEN {
            "forbidden"
        } else {
            "error"
        };
        return json_response(
            &ServerStatusErrorResponse {
                status: status_label,
                message: &msg,
            },
            status,
        );
    }
    let is_read_only = is_read_only_bridge_command(&cmd);
    let mut is_shared_agent_cmd = false;
    if matches!(
        cmd,
        tonalang::ffi::StudioBridgeRequest::RunCoProducerAgent { .. }
    ) {
        let room_policy = match resolve_effective_agent_room_policy(
            ctx.collab_manager,
            &slot.session_id,
            auth.headers,
            auth.body_agent_room_policies,
            auth.has_invalid_body_agent_room_policy,
        ) {
            Ok(p) => p,
            Err(policy_err) => {
                return json_response(
                    &ServerStatusErrorResponse {
                        status: "error",
                        message: &policy_err,
                    },
                    400,
                );
            }
        };
        match room_policy {
            SharedRoomAgentPolicy::Disabled => {
                return json_response(
                    &ServerStatusErrorResponse {
                        status: "forbidden",
                        message: "AI Co-Producer is disabled by room policy",
                    },
                    STATUS_FORBIDDEN,
                );
            }
            SharedRoomAgentPolicy::OwnerOnly if auth.effective_role != Some(SessionRole::Owner) => {
                return json_response(
                    &ServerStatusErrorResponse {
                        status: "forbidden",
                        message: "AI Co-Producer is restricted to room Owner by agent_room_policy",
                    },
                    STATUS_FORBIDDEN,
                );
            }
            SharedRoomAgentPolicy::OwnerOnly | SharedRoomAgentPolicy::Everyone => {}
        }
        is_shared_agent_cmd = ctx.collab_manager.is_shared_collab_room(&slot.session_id)
            || room_policy != SharedRoomAgentPolicy::Everyone;
    }
    let explicit_empty_agent_src =
        if let tonalang::ffi::StudioBridgeRequest::RunCoProducerAgent { ref source, .. } = cmd {
            if let Some(explicit_src) = source {
                sync_explicit_main_code_to_slot(
                    slot,
                    ctx.collab_manager,
                    explicit_src,
                    "HTTP RunCoProducerAgent explicit source",
                );
            }
            source.as_ref().filter(|s| s.trim().is_empty()).cloned()
        } else {
            None
        };
    let pre_agent_ws = matches!(
        cmd,
        tonalang::ffi::StudioBridgeRequest::RunCoProducerAgent { .. }
    )
    .then(|| slot.tool_session.workspace());
    tonalang::agent_tools::sync_thread_workspace_session(&slot.tool_session);
    let resp = with_server_plugin_sandbox(|| {
        with_proposal_only_workspace_tools(is_shared_agent_cmd, || {
            slot.studio_instance.execute_command(cmd)
        })
    });
    if let tonalang::ffi::StudioBridgeResponse::Error { ref message } = resp
        && is_server_render_guard_rejection(message)
    {
        return json_response(&resp, 400);
    }
    if !is_read_only && !is_shared_agent_cmd {
        match resp {
            tonalang::ffi::StudioBridgeResponse::DocumentUpdated {
                ref code,
                revision,
                ref workspace_files,
                ..
            } => {
                let mut synced_files = workspace_files.clone();
                synced_files.insert(String::from("main.tona"), code.clone());
                if let Err(e) = ctx.collab_manager.try_sync_authoritative_workspace_files(
                    &slot.session_id,
                    code,
                    &synced_files,
                    "HTTP studio mutation",
                ) {
                    eprintln!("[tona_server] Failed to sync authoritative source: {e}");
                }
                slot.tool_session
                    .set_workspace(build_workspace_state_with_files(
                        code,
                        revision,
                        &synced_files,
                    ));
                slot.record_synced_collab(ctx.collab_manager);
            }
            tonalang::ffi::StudioBridgeResponse::WorkspaceUpdated {
                ref master_source,
                ref track_sources,
                ref workspace_files,
                revision,
                ..
            } => {
                let mut merged_files = workspace_files.clone();
                for (k, v) in track_sources {
                    let has_vs_ext = Path::new(k.as_str()).extension().is_some_and(|ext| {
                        ext.eq_ignore_ascii_case("tona") || ext.eq_ignore_ascii_case("vs")
                    });
                    let norm_k = if k == "main.tona" || (k.starts_with("tracks/") && has_vs_ext) {
                        k.clone()
                    } else if has_vs_ext {
                        format!("tracks/{k}")
                    } else {
                        format!("tracks/{k}.tona")
                    };
                    merged_files.entry(norm_k).or_insert_with(|| v.clone());
                }
                if let Err(e) = ctx.collab_manager.try_sync_authoritative_workspace_files(
                    &slot.session_id,
                    master_source,
                    &merged_files,
                    "HTTP workspace mutation",
                ) {
                    eprintln!("[tona_server] Failed to sync authoritative workspace source: {e}");
                }
                slot.tool_session
                    .set_workspace(build_workspace_state_with_files(
                        master_source,
                        revision,
                        &merged_files,
                    ));
                slot.record_synced_collab(ctx.collab_manager);
            }
            tonalang::ffi::StudioBridgeResponse::AgentReply { .. } => {
                if let Some(prev_ws) = pre_agent_ws {
                    let mut updated_ws = tonalang::agent_tools::get_active_workspace_state();
                    if let Some(empty_src) = explicit_empty_agent_src
                        && updated_ws.rev == prev_ws.rev
                        && updated_ws.staged_patches.is_empty()
                    {
                        updated_ws
                            .files
                            .insert(String::from("main.tona"), empty_src);
                    }
                    slot.tool_session.set_workspace(updated_ws.clone());
                    sync_agent_workspace_mutation(slot, ctx.collab_manager, &prev_ws, &updated_ws);
                }
            }
            _ => {}
        }
    }
    json_response(&resp, 200)
}

#[cfg(test)]
#[must_use]
pub fn handle_tona_command(
    headers: &HeaderMap,
    query: &str,
    body: &str,
    ctx: &AgentHttpContext<'_>,
) -> Response {
    handle_tona_command_with_parsed(headers, query, body, None, ctx)
}

#[must_use]
pub fn handle_tona_command_with_parsed(
    headers: &HeaderMap,
    query: &str,
    body: &str,
    pre_parsed: Option<tonalang::ffi::StudioBridgeRequest>,
    ctx: &AgentHttpContext<'_>,
) -> Response {
    let probe = extract_command_session_probe(body);
    let body_session = probe.session_id.as_deref();
    let rbac_session = extract_request_session_id(headers, query, body_session);
    let peer_identity =
        match resolve_request_peer_identity(headers, query, probe.peer_id.as_deref()) {
            Ok(id) => id,
            Err(msg) => return json_response(&ServerSimpleErrorResponse { error: &msg }, 400),
        };
    let rest_auth = tonalang::collab::ws::extract_collab_rest_auth_context(headers, false);
    let effective_role = match tonalang::collab::ws::resolve_http_effective_role(
        ctx.collab_manager,
        rbac_session.as_deref().unwrap_or(DEFAULT_SERVER_SESSION_ID),
        &peer_identity.effective_query,
        body,
        &rest_auth,
    ) {
        Ok(role_opt) => role_opt,
        Err((status, err_json)) => return raw_json_response(err_json, status),
    };

    let parsed_op_record = if probe.has_op {
        match serde_json::from_str::<tonalang::collab::OpLogRecord>(body) {
            Ok(record) => Some(record),
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    "Body contained `op` field but did not match OpLogRecord; falling through to command handler"
                );
                None
            }
        }
    } else {
        None
    };

    if let Some(record) = parsed_op_record {
        if let Some(role) = effective_role
            && !role.can_write_ast()
            && !matches!(
                record.op,
                tonalang::collab::CollabIntentOp::SetTrackSolo { .. }
            )
        {
            let env = tonalang::collab::SessionOpEnvelope::Reject {
                op_id: record.op_id,
                reason: tonalang::collab::SessionRejectReason::PermissionDenied,
                message: format!("Role {role:?} is not permitted to mutate session state"),
            };
            return json_response(&env, STATUS_FORBIDDEN);
        }
        let session_id = extract_request_session_id(headers, query, body_session);
        let slot = match ctx
            .session_registry
            .get_or_create_slot(session_id.as_deref())
        {
            Ok(s) => s,
            Err(err) => {
                return json_response(
                    &ServerStatusErrorResponse {
                        status: "error",
                        message: &err,
                    },
                    500,
                );
            }
        };
        return match ctx.collab_manager.submit_session_op_with_role(
            &slot.session_id,
            record,
            effective_role,
        ) {
            Ok(env) => {
                if let tonalang::collab::SessionOpEnvelope::OpCommitted(ref committed) = env {
                    match ctx.collab_manager.get_session(&slot.session_id) {
                        Ok(Some(view)) => {
                            slot.sync_from_collab_view(&view);
                        }
                        Ok(None) => {
                            tracing::warn!(
                                session_id = %slot.session_id,
                                rev = committed.rev,
                                "Session view missing from collab_manager after OpCommitted"
                            );
                        }
                        Err(err) => {
                            tracing::warn!(
                                session_id = %slot.session_id,
                                rev = committed.rev,
                                error = %err,
                                "Failed loading authoritative view from collab_manager after OpCommitted"
                            );
                        }
                    }
                }
                let status = if matches!(env, tonalang::collab::SessionOpEnvelope::Reject { .. }) {
                    STATUS_FORBIDDEN
                } else {
                    200
                };
                json_response(&env, status)
            }
            Err(e) => json_response(
                &ServerStatusErrorResponse {
                    status: "error",
                    message: &e,
                },
                500,
            ),
        };
    }

    let cmd = match pre_parsed {
        Some(c) => c,
        None => match serde_json::from_str::<tonalang::ffi::StudioBridgeRequest>(body) {
            Ok(c) => c,
            Err(err) => {
                let msg = format!("Invalid StudioBridgeRequest JSON: {err}");
                return json_response(
                    &ServerStatusErrorResponse {
                        status: "error",
                        message: &msg,
                    },
                    400,
                );
            }
        },
    };

    if let Some(role) = effective_role {
        if !role.can_write_ast() && !cmd.is_viewer_read_only_command() {
            let msg = format!("Role {role:?} is not permitted to mutate session state");
            return json_response(
                &ServerStatusErrorResponse {
                    status: "forbidden",
                    message: &msg,
                },
                STATUS_FORBIDDEN,
            );
        }
        if role.is_jammer() && cmd.is_jammer_unconditionally_forbidden() {
            let msg = format!(
                "Role {role:?} is not permitted to delete tracks or restore historical revisions"
            );
            return json_response(
                &ServerStatusErrorResponse {
                    status: "forbidden",
                    message: &msg,
                },
                STATUS_FORBIDDEN,
            );
        }
    }

    // Commands carrying an internal target `session_hash` must NEVER implicitly switch the
    // caller's session slot via body `session_hash`; the caller must bind via header/query.
    let effective_body_session = if cmd.requires_strict_caller_session_binding() {
        None
    } else {
        body_session
    };
    let session_id = extract_request_session_id(headers, query, effective_body_session);
    let slot = match ctx
        .session_registry
        .get_or_create_slot(session_id.as_deref())
    {
        Ok(s) => s,
        Err(err) => {
            return json_response(
                &ServerStatusErrorResponse {
                    status: "error",
                    message: &err,
                },
                500,
            );
        }
    };
    if effective_role == Some(SessionRole::Jammer)
        && let Err(msg) = check_jammer_bridge_command_allowed(&cmd, &slot, ctx.collab_manager)
    {
        return json_response(
            &ServerStatusErrorResponse {
                status: "forbidden",
                message: &msg,
            },
            STATUS_FORBIDDEN,
        );
    }
    if let Err(lock_msg) = check_bridge_command_track_locks(
        &cmd,
        &slot,
        ctx.collab_manager,
        peer_identity.peer_id.as_deref(),
        effective_role,
    ) {
        return json_response(
            &ServerStatusErrorResponse {
                status: "forbidden",
                message: &lock_msg,
            },
            STATUS_FORBIDDEN,
        );
    }
    let auth = BridgeCommandAuth {
        headers,
        effective_role,
        body_agent_room_policies: &probe.agent_room_policies,
        has_invalid_body_agent_room_policy: probe.has_invalid_agent_room_policy,
    };
    handle_tona_bridge_command(cmd, &slot, &auth, ctx)
}

#[must_use]
pub fn handle_tona_compile(body: String) -> Response {
    let code = try_parse_json_dto::<TonaCompileHttpRequest>(&body)
        .and_then(|dto| dto.code)
        .unwrap_or(body);

    let result = tonalang::compile(&code);
    let is_valid = result.diagnostics.iter().all(|d| d.severity != "error");
    json_response(
        &TonaCompileHttpResponse {
            is_valid,
            diagnostics: result.diagnostics,
            ast: result.ast,
            graph: result.graph,
        },
        200,
    )
}

#[must_use]
pub fn handle_tona_render(
    headers: &HeaderMap,
    query: &str,
    body: String,
    session_registry: &SessionInstanceRegistry,
) -> Response {
    let parsed = try_parse_json_dto::<TonaRenderHttpRequest>(&body);
    let body_sid = parsed.as_ref().and_then(|dto| dto.session_id.as_deref());
    let session_id = extract_request_session_id(headers, query, body_sid);
    let slot = match session_registry.get_or_create_slot(session_id.as_deref()) {
        Ok(s) => s,
        Err(err) => {
            return json_response(
                &ServerStatusErrorResponse {
                    status: "error",
                    message: &err,
                },
                500,
            );
        }
    };
    let code_override = if let Some(ref dto) = parsed {
        dto.code.as_deref().map(|s| {
            if s.trim().is_empty() {
                String::from(EMPTY_RENDER_SENTINEL_VS)
            } else {
                s.to_string()
            }
        })
    } else if !body.trim().is_empty() {
        Some(body)
    } else {
        None
    };
    let raw_duration = parsed
        .as_ref()
        .and_then(|dto| dto.duration)
        .unwrap_or(DEFAULT_SERVER_RENDER_DURATION_SECS);
    let duration_secs = match validate_server_render_duration_secs(raw_duration) {
        Ok(valid) => valid,
        Err(msg) => {
            return json_response(
                &ServerStatusErrorResponse {
                    status: "error",
                    message: &msg,
                },
                400,
            );
        }
    };

    match slot
        .studio_instance
        .render_source_with_session_samples(code_override.as_deref(), duration_secs)
    {
        Ok((graph, left, right)) => {
            let left_peak = left.iter().copied().fold(0.0_f32, |a, b| a.max(b.abs()));
            let right_peak = right.iter().copied().fold(0.0_f32, |a, b| a.max(b.abs()));
            json_response(
                &TonaRenderSuccessResponse {
                    status: "success",
                    session_id: &slot.session_id,
                    duration_secs,
                    sample_rate: 44100,
                    samples_count: left.len(),
                    bpm: graph.bpm,
                    root_note: graph.root,
                    scale: graph.scale,
                    nodes_count: graph.nodes.len(),
                    events_count: graph.events.len(),
                    left_peak,
                    right_peak,
                    peak: left_peak.max(right_peak),
                },
                200,
            )
        }
        Err(diagnostics) => json_response(
            &TonaRenderCompileErrorResponse {
                status: "compile_error",
                diagnostics,
            },
            400,
        ),
    }
}

#[must_use]
pub fn handle_tona_completions(query: &str) -> Response {
    let prefix = query
        .split('&')
        .find_map(|part| part.strip_prefix("prefix="))
        .unwrap_or("");
    let completions = get_completions(prefix);
    json_response(
        &TonaCompletionsHttpResponse {
            prefix,
            count: completions.len(),
            completions,
        },
        200,
    )
}

#[cfg(test)]
mod tests {
    use audio_engine::engine::input_capture::{WavEncodingFormat, encode_wav_bytes};
    use axum::http::HeaderMap;
    use tonalang::{
        agent_tools::StudioWorkspaceState, collab::CollabSessionManager,
        server_hardening::BlobQuotaConfig,
    };

    use super::{
        AgentHttpContext, CustomAgentEndpointPolicy, SessionInstanceRegistry, handle_agent_chat,
        handle_tona_blob_fetch, handle_tona_blob_upload, handle_tona_command, handle_tona_render,
        read_request_body_bytes, read_request_body_string, sync_agent_workspace_mutation,
    };

    #[tokio::test]
    async fn m40_1_agent_chat_config_required_and_single_put_collab_sample_cas() {
        let dir = tempfile::tempdir().expect("tempdir");
        let collab = CollabSessionManager::with_storage(dir.path()).expect("collab storage");
        let registry = SessionInstanceRegistry::new(dir.path().to_path_buf(), collab.clone());
        let ctx = AgentHttpContext {
            collab_manager: &collab,
            session_registry: &registry,
            endpoint_policy: CustomAgentEndpointPolicy::LoopbackOnly,
            blob_quota: BlobQuotaConfig::default(),
        };
        let empty_hdrs = HeaderMap::new();

        // 1. Canonical single-key payload without configured endpoint -> HTTP 200 config_required
        if tonalang::agent_tools::try_resolve_llm_endpoint().is_err() {
            let body = r#"{"cmd":"run_co_producer_agent","prompt":"add warm chords","mode":"Compose","code":"bpm: 120\n","session_id":"sess_01"}"#;
            let resp = handle_agent_chat(&empty_hdrs, "", body, &ctx);
            assert_eq!(resp.status().as_u16(), 200);
            let txt = read_request_body_string(&empty_hdrs, resp.into_body(), 8192, None)
                .await
                .expect("read config_required body");
            let parsed: serde_json::Value = serde_json::from_str(&txt).expect("parse json");
            assert_eq!(parsed["status"], "config_required");
            assert_eq!(parsed["agent_status"], "config_required");
            assert_eq!(parsed["is_error"], false);
            assert!(txt.contains("Studio Settings"));
            assert!(txt.contains("TONA_LLM_ENDPOINT"));
            assert!(!txt.contains("/home/"));
        }

        // 2. Single PUT /api/vibe/blobs/<sha>?session_id=sess_01&name=vox_take.wav satisfies peer GET
        //    AND registers the WAV in the server session's studio_instance for server-side render!
        let samples: Vec<f32> = (0..960)
            .map(|i| (core::f32::consts::TAU * 440.0 * (i as f32) / 48_000.0).sin() * 0.5)
            .collect();
        let (wav_bytes, sha) = encode_wav_bytes(&samples, 1, 48_000, WavEncodingFormat::Pcm16);
        let put_resp = handle_tona_blob_upload(
            &empty_hdrs,
            &sha,
            "session_id=sess_01&name=audio%2Frec%2Fvox_take1.wav",
            &wav_bytes,
            &ctx,
        );
        assert_eq!(put_resp.status().as_u16(), 200);

        let get_resp = handle_tona_blob_fetch(&empty_hdrs, &sha, "session_id=sess_01", false, &ctx);
        assert_eq!(get_resp.status().as_u16(), 200);
        let fetched = read_request_body_bytes(&empty_hdrs, get_resp.into_body(), 65_536, None)
            .await
            .expect("read cas blob");
        assert_eq!(fetched, wav_bytes);

        let slot = registry
            .get_or_create_slot(Some("sess_01"))
            .expect("session slot");
        let (_graph, left, _right) = slot
            .studio_instance
            .render_source_with_session_samples(
                Some(
                    r#"bpm: 120
vox = Audio()
song {
    vox 1 "audio/rec/vox_take1.wav"
}
"#,
                ),
                0.25,
            )
            .expect("render session with single-PUT sample");
        let peak = left.iter().copied().fold(0.0_f32, |a, b| a.max(b.abs()));
        assert!(
            peak > 0.05,
            "single-PUT collab CAS sample must render audibly in server session, got peak={peak}"
        );
    }

    #[tokio::test]
    async fn m41_10c_sync_agent_workspace_mutation_and_explicit_empty_code_overwrite_main_vs() {
        let dir = tempfile::tempdir().expect("tempdir");
        let collab = CollabSessionManager::with_storage(dir.path()).expect("collab storage");
        let registry = SessionInstanceRegistry::new(dir.path().to_path_buf(), collab.clone());
        let ctx = AgentHttpContext {
            collab_manager: &collab,
            session_registry: &registry,
            endpoint_policy: CustomAgentEndpointPolicy::LoopbackOnly,
            blob_quota: BlobQuotaConfig::default(),
        };
        let hdrs = HeaderMap::new();

        let seed_body = r#"{"cmd":"load_script","code":"bpm: 120\nkick = Drum(#kick)\n#intro 1bar {\n    kick [X _ X _]\n}\n","quantized":true,"session_id":"clear_unit_01"}"#;
        let seed_resp = handle_tona_command(&hdrs, "session_id=clear_unit_01", seed_body, &ctx);
        assert_eq!(seed_resp.status().as_u16(), 200);

        // 1. Omitted `code` (`None`) preserves existing `main.vs`.
        let omitted_chat = r#"{"prompt":"inspect mix","session_id":"clear_unit_01"}"#;
        let resp_omitted = handle_agent_chat(&hdrs, "", omitted_chat, &ctx);
        assert!(matches!(resp_omitted.status().as_u16(), 200 | 502));
        let slot = registry
            .get_or_create_slot(Some("clear_unit_01"))
            .expect("slot");
        assert!(
            slot.tool_session
                .workspace()
                .files
                .get("main.tona")
                .is_some_and(|s| s.contains("kick = Drum(#kick)")),
            "omitted `code` field must preserve existing session `main.vs`"
        );

        // 2. Explicit `"code": ""` in `/api/vibe/render` renders silent empty override without clobbering `None`.
        let render_empty = handle_tona_render(
            &hdrs,
            "",
            String::from(r#"{"session_id":"clear_unit_01","code":"","duration":0.25}"#),
            &registry,
        );
        assert_eq!(render_empty.status().as_u16(), 200);
        let render_json: serde_json::Value = serde_json::from_str(
            &read_request_body_string(&hdrs, render_empty.into_body(), 8192, None)
                .await
                .expect("read render empty body"),
        )
        .expect("parse render empty json");
        assert_eq!(render_json["events_count"], 0);

        // 3. `sync_agent_workspace_mutation` syncs when `updated_ws.files["main.tona"]` is cleared to `""`.
        let prev_ws = slot.tool_session.workspace();
        let cleared_ws = StudioWorkspaceState::new(String::new(), prev_ws.rev + 1);
        slot.tool_session.set_workspace(cleared_ws.clone());
        sync_agent_workspace_mutation(&slot, &collab, &prev_ws, &cleared_ws);

        let view = collab
            .create_or_get_session(Some("clear_unit_01"), None, None)
            .expect("collab session view");
        assert_eq!(
            view.source, "",
            "sync_agent_workspace_mutation must overwrite collab `main.vs` with empty string"
        );
    }

    #[test]
    fn gate_r_c2_command_rbac_jammer_viewer_audition_and_owner_only_ai() {
        use axum::http::HeaderValue;
        use tonalang::collab::{CollabIntentOp, OpLogRecord, SessionRole, TextSpanPatch};

        let dir = tempfile::tempdir().expect("tempdir");
        let collab = CollabSessionManager::with_storage(dir.path()).expect("collab");
        let registry = SessionInstanceRegistry::new(dir.path().to_path_buf(), collab.clone());
        let ctx = AgentHttpContext {
            collab_manager: &collab,
            session_registry: &registry,
            endpoint_policy: CustomAgentEndpointPolicy::LoopbackOnly,
            blob_quota: BlobQuotaConfig::default(),
        };
        let sid = "c2rbac0001";
        let seed_src = r#"bpm: 124
bass = Saw(cutoff: 400hz)
lead = PolySynth(cutoff: 1000hz)
"#;
        let _seed = collab
            .create_or_get_session(Some(sid), Some("C2 Room"), Some(seed_src))
            .expect("seed");

        let mut jammer_hdrs = HeaderMap::new();
        jammer_hdrs.insert("X-Tona-Role", HeaderValue::from_static("jammer"));

        // 1. Jammer OpLogRecord: blocked from SetPeerRole, DeleteTrack, and destructive EditCodeSpan!
        let set_role_op = serde_json::to_string(&OpLogRecord::new_intent(
            "op_esc",
            "unreg_jam",
            1,
            CollabIntentOp::SetPeerRole {
                target_peer_id: String::from("unreg_jam"),
                role: SessionRole::Owner,
            },
        ))
        .expect("ser");
        assert_eq!(
            super::handle_tona_command(
                &jammer_hdrs,
                &format!("session_id={sid}"),
                &set_role_op,
                &ctx
            )
            .status()
            .as_u16(),
            403
        );
        let del_track_op = serde_json::to_string(&OpLogRecord::new_intent(
            "op_del",
            "unreg_jam",
            1,
            CollabIntentOp::DeleteTrack {
                track_id: String::from("bass"),
            },
        ))
        .expect("ser");
        assert_eq!(
            super::handle_tona_command(
                &jammer_hdrs,
                &format!("session_id={sid}"),
                &del_track_op,
                &ctx
            )
            .status()
            .as_u16(),
            403
        );
        let wipe_op = serde_json::to_string(&OpLogRecord::new_span_patch(
            "op_wipe",
            "unreg_jam",
            1,
            TextSpanPatch::new(0, seed_src.len(), ""),
        ))
        .expect("ser");
        assert_eq!(
            super::handle_tona_command(&jammer_hdrs, &format!("session_id={sid}"), &wipe_op, &ctx)
                .status()
                .as_u16(),
            403
        );

        // 2. Jammer StudioBridgeRequest: blocked from LoadScript deleting tracks & DispatchStudioEvent DeleteTrack!
        let del_script = r#"{"cmd":"load_script","code":"bpm: 124\nlead = PolySynth(cutoff: 1000hz)\n","quantized":false}"#;
        assert_eq!(
            super::handle_tona_command(
                &jammer_hdrs,
                &format!("session_id={sid}"),
                del_script,
                &ctx
            )
            .status()
            .as_u16(),
            403
        );
        let del_ev = r#"{"cmd":"dispatch_studio_event","event":{"event_kind":"delete_track","track_id":"bass"}}"#;
        assert_eq!(
            super::handle_tona_command(&jammer_hdrs, &format!("session_id={sid}"), del_ev, &ctx)
                .status()
                .as_u16(),
            403
        );

        // 3. OwnerOnly AI policy on POST /api/tona/command blocks Producer (403)!
        let mut prod_owner_only = HeaderMap::new();
        prod_owner_only.insert("X-Tona-Role", HeaderValue::from_static("producer"));
        prod_owner_only.insert(
            "X-Tona-Agent-Room-Policy",
            HeaderValue::from_static("owner_only"),
        );
        let ai_cmd = r#"{"cmd":"run_co_producer_agent","prompt":"add hihat"}"#;
        assert_eq!(
            super::handle_tona_command(
                &prod_owner_only,
                &format!("session_id={sid}"),
                ai_cmd,
                &ctx
            )
            .status()
            .as_u16(),
            403
        );

        // 4. ReadOnlyViewer CAN execute strictly read-only commands AND IndependentAudition SetTrackSolo!
        let mut viewer_hdrs = HeaderMap::new();
        viewer_hdrs.insert("X-Tona-Role", HeaderValue::from_static("viewer"));
        for ro_body in [
            r#"{"cmd":"get_state"}"#,
            r#"{"cmd":"get_workspace_lens"}"#,
            r#"{"cmd":"get_lens"}"#,
            r#"{"cmd":"get_studio_state"}"#,
            r#"{"cmd":"get_touch_completions","cursor_byte":4}"#,
        ] {
            assert_eq!(
                super::handle_tona_command(
                    &viewer_hdrs,
                    &format!("session_id={sid}"),
                    ro_body,
                    &ctx
                )
                .status()
                .as_u16(),
                200,
                "ReadOnlyViewer must be allowed to execute {ro_body}"
            );
        }
        let solo_op = serde_json::to_string(&OpLogRecord::new_intent(
            "op_v_solo",
            "viewer_1",
            1,
            CollabIntentOp::SetTrackSolo {
                track_id: String::from("bass"),
                solo: true,
            },
        ))
        .expect("ser");
        assert_eq!(
            super::handle_tona_command(&viewer_hdrs, &format!("session_id={sid}"), &solo_op, &ctx)
                .status()
                .as_u16(),
            200,
            "ReadOnlyViewer must be allowed to execute IndependentAudition SetTrackSolo"
        );
    }

    #[tokio::test]
    async fn server_hardening_dispatch_events_agent_ordering_peer_id_and_cas_cache() {
        let dir = tempfile::tempdir().expect("tempdir");
        let collab = CollabSessionManager::with_storage(dir.path()).expect("collab storage");
        let registry = SessionInstanceRegistry::new(dir.path().to_path_buf(), collab.clone());
        let ctx = AgentHttpContext {
            collab_manager: &collab,
            session_registry: &registry,
            endpoint_policy: CustomAgentEndpointPolicy::LoopbackOnly,
            blob_quota: BlobQuotaConfig::default(),
        };
        let sid = "auditroom01";
        let initial_code = r#"bpm: 120
// role_lock: bass = @alice
bass = Saw()
lead = Sine()
"#;
        let _seed = collab
            .create_or_get_session(Some(sid), Some("Audit Room"), Some(initial_code))
            .expect("create session");
        collab
            .set_peer_session_role(sid, "@jam", tonalang::collab::SessionRole::Jammer)
            .expect("register jammer");
        collab
            .set_peer_session_role(
                sid,
                "@viewer",
                tonalang::collab::SessionRole::ReadOnlyViewer,
            )
            .expect("register viewer");
        collab
            .set_peer_session_role(sid, "@bob", tonalang::collab::SessionRole::Producer)
            .expect("register bob");

        let mut jam_hdrs = HeaderMap::new();
        jam_hdrs.insert("X-Tona-Peer-Id", "@jam".parse().expect("hdr"));
        let mut disabled_hdrs = jam_hdrs.clone();
        disabled_hdrs.insert("X-Tona-Agent-Room-Policy", "disabled".parse().expect("hdr"));

        // 1. RunCoProducerAgent with Disabled policy and destructive source MUST NOT overwrite session.
        let wipe_agent = r#"{"cmd":"run_co_producer_agent","prompt":"hi","source":"bpm: 120\n"}"#;
        let resp = super::handle_tona_command(
            &disabled_hdrs,
            &format!("session_id={sid}"),
            wipe_agent,
            &ctx,
        );
        assert_eq!(resp.status().as_u16(), 403);
        let after = collab
            .get_session(sid)
            .expect("get session")
            .expect("session exists");
        assert_eq!(after.source, initial_code);

        // 2. Non-destructive RunCoProducerAgent with Disabled policy MUST also leave session untouched.
        let mut bob_disabled = HeaderMap::new();
        bob_disabled.insert("X-Tona-Peer-Id", "@bob".parse().expect("hdr"));
        bob_disabled.insert("X-Tona-Agent-Room-Policy", "disabled".parse().expect("hdr"));
        let edit_agent = r#"{"cmd":"run_co_producer_agent","prompt":"hi","source":"bpm: 128\n// role_lock: bass = @alice\nbass = Saw()\nlead = Sine()\n"}"#;
        let resp_edit = super::handle_tona_command(
            &bob_disabled,
            &format!("session_id={sid}"),
            edit_agent,
            &ctx,
        );
        assert_eq!(resp_edit.status().as_u16(), 403);
        let after_edit = collab
            .get_session(sid)
            .expect("get session")
            .expect("session exists");
        assert_eq!(after_edit.source, initial_code);

        // 3. handle_agent_chat without configured endpoint MUST NOT mutate session source.
        if tonalang::agent_tools::try_resolve_llm_endpoint().is_err() {
            let chat_body = format!(r#"{{"prompt":"hi","code":"bpm: 99\n","session_id":"{sid}"}}"#);
            let chat_resp = handle_agent_chat(&jam_hdrs, "", &chat_body, &ctx);
            assert_eq!(chat_resp.status().as_u16(), 200);
            let after_chat = collab
                .get_session(sid)
                .expect("get session")
                .expect("session exists");
            assert_eq!(after_chat.source, initial_code);
        }

        // 4. DispatchStudioEvent Jammer bans (previously bypassed via `_ => false`).
        for forbidden_event in [
            r#"{"cmd":"dispatch_studio_event","event":{"event_kind":"delete_tracks","track_ids":["lead"]}}"#,
            r#"{"cmd":"dispatch_studio_event","event":{"event_kind":"create_project","name":"x"}}"#,
            r#"{"cmd":"dispatch_studio_event","event":{"event_kind":"switch_project","target_id":"x"}}"#,
            r#"{"cmd":"dispatch_studio_event","event":{"event_kind":"delete_project","target_id":"x"}}"#,
            r#"{"cmd":"dispatch_studio_event","event":{"event_kind":"save_project_as","name":"x"}}"#,
            r#"{"cmd":"dispatch_studio_event","event":{"event_kind":"rename_project","target_id":"x","name":"y"}}"#,
            r#"{"cmd":"dispatch_studio_event","event":{"event_kind":"import_tona_file","source":"bpm: 120\n"}}"#,
            r#"{"cmd":"dispatch_studio_event","event":{"event_kind":"set_track_role_lock","track_id":"bass","role":"@jam"}}"#,
            r#"{"cmd":"dispatch_studio_event","event":{"event_kind":"delete_section","name":"main"}}"#,
        ] {
            let r = super::handle_tona_command(
                &jam_hdrs,
                &format!("session_id={sid}"),
                forbidden_event,
                &ctx,
            );
            assert_eq!(
                r.status().as_u16(),
                403,
                "Jammer must be blocked from {forbidden_event}"
            );
        }

        // 5. DispatchStudioEvent ExportFlacAudio & ExportStemsZip are rate-limited.
        for rl_json in [
            r#"{"cmd":"dispatch_studio_event","event":{"event_kind":"export_flac_audio"}}"#,
            r#"{"cmd":"dispatch_studio_event","event":{"event_kind":"export_stems_zip"}}"#,
        ] {
            let req: tonalang::ffi::StudioBridgeRequest =
                serde_json::from_str(rl_json).expect("parse export event");
            assert!(
                req.is_server_rate_limited_render_command(),
                "Expected rate-limited: {rl_json}"
            );
        }

        // 6. DispatchStudioEvent track locks block @bob on @alice-locked `bass`, allow on `lead`.
        let mut bob_hdrs = HeaderMap::new();
        bob_hdrs.insert("X-Tona-Peer-Id", "@bob".parse().expect("hdr"));
        let locked_ev = r#"{"cmd":"dispatch_studio_event","event":{"event_kind":"set_track_volume","track_id":"bass","volume":0.5}}"#;
        let locked_r =
            super::handle_tona_command(&bob_hdrs, &format!("session_id={sid}"), locked_ev, &ctx);
        assert_eq!(locked_r.status().as_u16(), 403);

        let batch_locked_ev = r#"{"cmd":"dispatch_studio_event","event":{"event_kind":"set_tracks_color","track_ids":["lead","bass"],"color_hex":"ff0000"}}"#;
        let batch_r = super::handle_tona_command(
            &bob_hdrs,
            &format!("session_id={sid}"),
            batch_locked_ev,
            &ctx,
        );
        assert_eq!(batch_r.status().as_u16(), 403);

        // 7. Conflicting or delimiter-injected peer_id is rejected with 400.
        let conflict_r = super::handle_tona_command(
            &bob_hdrs,
            &format!("session_id={sid}&peer_id=@alice"),
            r#"{"cmd":"get_studio_state"}"#,
            &ctx,
        );
        assert_eq!(conflict_r.status().as_u16(), 400);

        let mut bad_hdrs = HeaderMap::new();
        bad_hdrs.insert("X-Tona-Peer-Id", "@bob&role=owner".parse().expect("hdr"));
        let bad_r = super::handle_tona_command(
            &bad_hdrs,
            &format!("session_id={sid}"),
            r#"{"cmd":"get_studio_state"}"#,
            &ctx,
        );
        assert_eq!(bad_r.status().as_u16(), 400);

        // 8. Blob upload honors X-Tona-Peer-Id for ReadOnlyViewer (403); GET/HEAD/If-None-Match 304.
        let payload = b"RIFF_dummy_cas_blob_bytes";
        let sha = tonalang::collab::compute_sha256_bytes_hex(payload);
        let mut viewer_hdrs = HeaderMap::new();
        viewer_hdrs.insert("X-Tona-Peer-Id", "@viewer".parse().expect("hdr"));
        let denied_put = handle_tona_blob_upload(
            &viewer_hdrs,
            &sha,
            &format!("session_id={sid}"),
            payload,
            &ctx,
        );
        assert_eq!(denied_put.status().as_u16(), 403);

        let ok_put =
            handle_tona_blob_upload(&bob_hdrs, &sha, &format!("session_id={sid}"), payload, &ctx);
        assert_eq!(ok_put.status().as_u16(), 200);

        let head_resp = handle_tona_blob_fetch(
            &HeaderMap::new(),
            &sha,
            &format!("session_id={sid}"),
            true,
            &ctx,
        );
        assert_eq!(head_resp.status().as_u16(), 200);
        assert_eq!(
            head_resp
                .headers()
                .get("Content-Length")
                .expect("Content-Length header")
                .to_str()
                .expect("utf8 Content-Length"),
            payload.len().to_string().as_str()
        );
        assert!(
            head_resp
                .headers()
                .get("Cache-Control")
                .expect("Cache-Control header")
                .to_str()
                .expect("utf8 Cache-Control")
                .contains("immutable")
        );

        let mut inm_hdrs = HeaderMap::new();
        inm_hdrs.insert("If-None-Match", format!("\"{sha}\"").parse().expect("etag"));
        let not_mod =
            handle_tona_blob_fetch(&inm_hdrs, &sha, &format!("session_id={sid}"), false, &ctx);
        assert_eq!(not_mod.status().as_u16(), 304);

        // 9. BounceInPlace excessive duration is rejected by server command guard.
        let slot = registry.get_or_create_slot(Some(sid)).expect("slot");
        let mut huge_bounce: tonalang::ffi::StudioBridgeRequest = serde_json::from_str(
            r#"{"cmd":"dispatch_studio_event","event":{"event_kind":"bounce_in_place","track_id":"lead","start_beat":0.0,"duration_beats":100000.0}}"#,
        )
        .expect("parse bounce");
        assert!(
            super::sanitize_server_bridge_command(
                &mut huge_bounce,
                &slot,
                CustomAgentEndpointPolicy::LoopbackOnly
            )
            .is_err()
        );
    }
}
