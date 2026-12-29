//! Exhaustive server-side access-control, render rate-limit, and track-lock target
//! classification for [`StudioDomainEvent`].
//!
//! Every `match` here omits a `_` wildcard so adding a new [`StudioDomainEvent`] variant forces
//! an explicit RBAC, rate-limit, and track-lock decision at compile time.

use alloc::vec::Vec;

use super::StudioDomainEvent;

/// Sequence target specification for [`StudioDomainEvent::RecordPolyphonicMidiNotes`],
/// mirroring `resolve_target_seq_index` in `live_and_sequencer.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecordMidiSeqTarget<'a> {
    pub seq_index: Option<usize>,
    pub track_id: Option<&'a str>,
}

/// Track, melodic-sequence, and drum-pattern targets mutated by a [`StudioDomainEvent`].
#[derive(Debug, Default)]
pub struct DomainEventTrackTargets<'a> {
    pub track_ids: Vec<&'a str>,
    pub seq_indices: Vec<usize>,
    pub pattern_indices: Vec<usize>,
    pub record_midi_target: Option<RecordMidiSeqTarget<'a>>,
    pub updating_only_role_lock: bool,
}

impl<'a> DomainEventTrackTargets<'a> {
    fn push_track(&mut self, id: &'a str) {
        let trimmed = id.trim();
        if !trimmed.is_empty() && !self.track_ids.contains(&trimmed) {
            self.track_ids.push(trimmed);
        }
    }

    fn push_track_opt(&mut self, id: Option<&'a str>) {
        if let Some(s) = id {
            self.push_track(s);
        }
    }
}

impl StudioDomainEvent {
    /// Returns `true` when this event is unconditionally forbidden for
    /// `SessionRole::Jammer` (destructive track/section deletion, VCS/history jumps,
    /// project lifecycle mutations, file imports, and role-lock changes).
    #[must_use]
    pub const fn is_jammer_unconditionally_forbidden(&self) -> bool {
        match self {
            Self::DeleteTrack { .. }
            | Self::DeleteTracks(_)
            | Self::DeleteSection(_)
            | Self::JjUndo
            | Self::Redo
            | Self::JjRestoreOp { .. }
            | Self::JjForkProject { .. }
            | Self::JjCheckoutRevision { .. }
            | Self::MergeJjCommits { .. }
            | Self::ResolveMergeConflict { .. }
            | Self::JjImportSyncBundle { .. }
            | Self::ResetProjectToStarter
            | Self::SetTrackRoleLock(_)
            | Self::CreateProject(_)
            | Self::SwitchProject(_)
            | Self::SaveProjectAs(_)
            | Self::RenameProject(_)
            | Self::DeleteProject(_)
            | Self::ImportTonaFile(_) => true,

            Self::SetTrackMix { .. }
            | Self::SetTrackMixDb { .. }
            | Self::SetTrackColor { .. }
            | Self::SetTrackVolume { .. }
            | Self::SetTrackPan { .. }
            | Self::SetTrackSend { .. }
            | Self::SetTrackOutputBus { .. }
            | Self::SetMasterVolume { .. }
            | Self::SetBpm { .. }
            | Self::SetQuantizedLaunch { .. }
            | Self::ToggleTrackMute { .. }
            | Self::ToggleTrackSolo { .. }
            | Self::SplitArrangementClip { .. }
            | Self::TrimArrangementClip { .. }
            | Self::MoveArrangementClip { .. }
            | Self::SlipArrangementClip { .. }
            | Self::UpdateClipFade { .. }
            | Self::UpdateClipGainAndTension { .. }
            | Self::SetClipMuted { .. }
            | Self::DuplicateArrangementClip { .. }
            | Self::UpsertAutomationPoint(_)
            | Self::UpdateClipAutomationPoint { .. }
            | Self::CycleClipAutomationCurve { .. }
            | Self::UpsertTempoNode { .. }
            | Self::AddCommentPin { .. }
            | Self::ReplyCommentPin { .. }
            | Self::SetCommentPinResolved { .. }
            | Self::SpawnTrackFile { .. }
            | Self::SavePreferences { .. }
            | Self::RegisterSampleCasAsset { .. }
            | Self::JjCreateKeyframeSnapshot { .. }
            | Self::JjCreateNamedSnapshot { .. }
            | Self::DiffJjCommits { .. }
            | Self::ApplyDeepLink { .. }
            | Self::AuditionMergeConflictSide { .. }
            | Self::ResolveMusicalConflict { .. }
            | Self::PreviewStyleMutation { .. }
            | Self::CommitAgentMutation { .. }
            | Self::CopySelection { .. }
            | Self::CutSelection { .. }
            | Self::BatchClipMutations { .. }
            | Self::PasteSelection { .. }
            | Self::DeleteSelection { .. }
            | Self::SelectAll { .. }
            | Self::ConsolidateSelection { .. }
            | Self::ToggleMetronome { .. }
            | Self::ApplySurgicalEdit { .. }
            | Self::PlayTestTone { .. }
            | Self::GetMusicalConflicts
            | Self::AudioRouteEvent { .. }
            | Self::BounceInPlace { .. }
            | Self::StartTakeRecording { .. }
            | Self::StopTakeRecording { .. }
            | Self::RenderCompTakes { .. }
            | Self::SetTrackArm { .. }
            | Self::SetScale { .. }
            | Self::SetLoopRegion { .. }
            | Self::ApplyWorkspaceFileEdit { .. }
            | Self::SetSidechainSource { .. }
            | Self::SetTimeSignature { .. }
            | Self::RenameTrack { .. }
            | Self::DuplicateTrack { .. }
            | Self::ReorderTrack { .. }
            | Self::UpsertMarker { .. }
            | Self::DeleteMarker { .. }
            | Self::UpdateClipProperties(_)
            | Self::PlaceAudioClipOnTimeline { .. }
            | Self::PlaceMultiStemAudioClips { .. }
            | Self::UpdateAudioClipProperties { .. }
            | Self::SetProjectSwing(_)
            | Self::SetMasterLimiter(_)
            | Self::SetSamplerBounds(_)
            | Self::SetVideoShaderParam(_)
            | Self::SetTrackAdsr(_)
            | Self::SetTrackEqLowShelf(_)
            | Self::SetTrackFilterCutoffResonance(_)
            | Self::SetTrackWavetable2D(_)
            | Self::SetTrackDrive(_)
            | Self::SetTrackReverb2D(_)
            | Self::SetTrackSampleReverse(_)
            | Self::SetTrackMacroRackMode(_)
            | Self::CommitTouchAutomationEnvelope(_)
            | Self::SetPianoRollStepLock(_)
            | Self::SetTrackWaveform { .. }
            | Self::SliceSampleToDrumPattern(_)
            | Self::CommitXyMorphPad(_)
            | Self::UpdateVideoOutStage(_)
            | Self::CaptureRetroactiveMidi(_)
            | Self::SpawnSampleChop(_)
            | Self::ReplaceSampleChopSteps(_)
            | Self::UpdateSampleChopParams(_)
            | Self::ApplyCompletionItem(_)
            | Self::AssignModulator { .. }
            | Self::SetModDepth { .. }
            | Self::RemoveModulator { .. }
            | Self::DeleteAutomationPoint { .. }
            | Self::SetTempoNodeCurve { .. }
            | Self::DeleteTempoNode { .. }
            | Self::SetSceneFollowAction { .. }
            | Self::RouteTrackToBus(_)
            | Self::SetTrackStereoWidth(_)
            | Self::SetTrackPhaseInvert(_)
            | Self::SetTrackSendPreFader(_)
            | Self::SaveUserDevicePreset(_)
            | Self::DeleteUserDevicePreset(_)
            | Self::ListUserDevicePresets
            | Self::SaveUserSongPreset(_)
            | Self::DeleteUserSongPreset(_)
            | Self::ListUserSongPresets
            | Self::ApplyDevicePreset(_)
            | Self::ToggleDeviceBypass(_)
            | Self::UpsertUserMacro(_)
            | Self::RenameUserMacro(_)
            | Self::RemoveUserMacro(_)
            | Self::CreateEmptyLaneClip { .. }
            | Self::SwapTrackInstrument(_)
            | Self::GroupTracksIntoFolderBus(_)
            | Self::UngroupFolderBus(_)
            | Self::RemoveTrackFromFolderBus(_)
            | Self::SetTracksColor(_)
            | Self::UnmuteAllTracks
            | Self::CreateSectionVariation(_)
            | Self::FreezeTrack(_)
            | Self::UnfreezeTrack(_)
            | Self::UpsertMeterChange(_)
            | Self::DeleteMeterChange(_)
            | Self::CommitSessionRecording(_)
            | Self::BakePunchInFxAtBeat(_)
            | Self::LaunchClipSlot(_)
            | Self::LaunchScene(_)
            | Self::StopClipTrack(_)
            | Self::MorphToSection(_)
            | Self::BackToArrangement(_)
            | Self::SetPunchInPad(_)
            | Self::UpsertPolyphonicNote(_)
            | Self::UpdatePolyphonicNoteFields(_)
            | Self::RemovePolyphonicNote(_)
            | Self::SyncPolyphonicStep(_)
            | Self::SetMelodicGridDivision(_)
            | Self::SetStepMicroTimingNudge(_)
            | Self::SetStepMelodicRatchet(_)
            | Self::RecordPolyphonicMidiNotes(_)
            | Self::SetDrumPatternBars(_)
            | Self::SetExtendedDrumStep(_)
            | Self::SetDrumStepFlam(_)
            | Self::SetDrumPatternSwing(_)
            | Self::SetDrumGrooveTemplate(_)
            | Self::BindDrumRackPadSample(_)
            | Self::SetDrumRackPadParam(_)
            | Self::SetSessionRecordingArmed(_)
            | Self::MovePolyphonicNotes(_)
            | Self::DeletePolyphonicNotes(_)
            | Self::ResizePolyphonicNotes(_)
            | Self::PastePolyphonicNotes(_)
            | Self::HumanizeMelodicSequence(_)
            | Self::StrumMelodicSequence(_)
            | Self::LegatoMelodicSequence(_)
            | Self::ApplyExpressionCurveToSequence(_)
            | Self::NoteOff(_)
            | Self::SetCellFollowAction(_)
            | Self::UpdateTrackEqBand(_)
            | Self::ListProjects
            | Self::ExportFlacAudio(_)
            | Self::ExportStemsZip(_)
            | Self::GetHoverInfo(_)
            | Self::GetDefinitionSpan(_)
            | Self::RebaseClientPendingEdits(_)
            | Self::PasteArrangementClip(_)
            | Self::SetClipColor(_)
            | Self::RenameArrangementClip(_)
            | Self::AddSection(_)
            | Self::RenameSection(_)
            | Self::ResizeSection(_)
            | Self::DuplicateSection(_)
            | Self::ReorderSections(_)
            | Self::AddWarpMarker(_)
            | Self::MoveWarpMarker(_)
            | Self::RemoveWarpMarker(_)
            | Self::SetClipCrossfade(_)
            | Self::GetClipWarpMarkers
            | Self::UnrecognizedEvent => false,
        }
    }

    /// Returns `true` when this event triggers expensive offline audio rendering or export
    /// and must consume a server-side render rate/concurrency permit.
    #[must_use]
    pub const fn is_server_rate_limited_render(&self) -> bool {
        match self {
            Self::BounceInPlace { .. }
            | Self::FreezeTrack(_)
            | Self::ConsolidateSelection { .. }
            | Self::RenderCompTakes { .. }
            | Self::ExportFlacAudio(_)
            | Self::ExportStemsZip(_) => true,

            Self::SetTrackMix { .. }
            | Self::SetTrackMixDb { .. }
            | Self::SetTrackColor { .. }
            | Self::SetTrackVolume { .. }
            | Self::SetTrackPan { .. }
            | Self::SetTrackSend { .. }
            | Self::SetTrackOutputBus { .. }
            | Self::SetMasterVolume { .. }
            | Self::SetBpm { .. }
            | Self::SetQuantizedLaunch { .. }
            | Self::ToggleTrackMute { .. }
            | Self::ToggleTrackSolo { .. }
            | Self::SplitArrangementClip { .. }
            | Self::TrimArrangementClip { .. }
            | Self::MoveArrangementClip { .. }
            | Self::SlipArrangementClip { .. }
            | Self::UpdateClipFade { .. }
            | Self::UpdateClipGainAndTension { .. }
            | Self::SetClipMuted { .. }
            | Self::DuplicateArrangementClip { .. }
            | Self::UpsertAutomationPoint(_)
            | Self::UpdateClipAutomationPoint { .. }
            | Self::CycleClipAutomationCurve { .. }
            | Self::UpsertTempoNode { .. }
            | Self::AddCommentPin { .. }
            | Self::ReplyCommentPin { .. }
            | Self::SetCommentPinResolved { .. }
            | Self::SpawnTrackFile { .. }
            | Self::SavePreferences { .. }
            | Self::RegisterSampleCasAsset { .. }
            | Self::JjUndo
            | Self::Redo
            | Self::JjRestoreOp { .. }
            | Self::JjForkProject { .. }
            | Self::JjCreateKeyframeSnapshot { .. }
            | Self::JjCreateNamedSnapshot { .. }
            | Self::JjCheckoutRevision { .. }
            | Self::DiffJjCommits { .. }
            | Self::ApplyDeepLink { .. }
            | Self::MergeJjCommits { .. }
            | Self::AuditionMergeConflictSide { .. }
            | Self::ResolveMergeConflict { .. }
            | Self::ResolveMusicalConflict { .. }
            | Self::PreviewStyleMutation { .. }
            | Self::CommitAgentMutation { .. }
            | Self::CopySelection { .. }
            | Self::CutSelection { .. }
            | Self::BatchClipMutations { .. }
            | Self::PasteSelection { .. }
            | Self::DeleteSelection { .. }
            | Self::SelectAll { .. }
            | Self::ToggleMetronome { .. }
            | Self::ApplySurgicalEdit { .. }
            | Self::PlayTestTone { .. }
            | Self::GetMusicalConflicts
            | Self::AudioRouteEvent { .. }
            | Self::JjImportSyncBundle { .. }
            | Self::ResetProjectToStarter
            | Self::StartTakeRecording { .. }
            | Self::StopTakeRecording { .. }
            | Self::SetTrackArm { .. }
            | Self::SetScale { .. }
            | Self::SetLoopRegion { .. }
            | Self::ApplyWorkspaceFileEdit { .. }
            | Self::SetSidechainSource { .. }
            | Self::SetTimeSignature { .. }
            | Self::DeleteTrack { .. }
            | Self::RenameTrack { .. }
            | Self::DuplicateTrack { .. }
            | Self::ReorderTrack { .. }
            | Self::UpsertMarker { .. }
            | Self::DeleteMarker { .. }
            | Self::UpdateClipProperties(_)
            | Self::PlaceAudioClipOnTimeline { .. }
            | Self::PlaceMultiStemAudioClips { .. }
            | Self::UpdateAudioClipProperties { .. }
            | Self::SetTrackRoleLock(_)
            | Self::SetProjectSwing(_)
            | Self::SetMasterLimiter(_)
            | Self::SetSamplerBounds(_)
            | Self::SetVideoShaderParam(_)
            | Self::SetTrackAdsr(_)
            | Self::SetTrackEqLowShelf(_)
            | Self::SetTrackFilterCutoffResonance(_)
            | Self::SetTrackWavetable2D(_)
            | Self::SetTrackDrive(_)
            | Self::SetTrackReverb2D(_)
            | Self::SetTrackSampleReverse(_)
            | Self::SetTrackMacroRackMode(_)
            | Self::CommitTouchAutomationEnvelope(_)
            | Self::SetPianoRollStepLock(_)
            | Self::SetTrackWaveform { .. }
            | Self::SliceSampleToDrumPattern(_)
            | Self::CommitXyMorphPad(_)
            | Self::UpdateVideoOutStage(_)
            | Self::CaptureRetroactiveMidi(_)
            | Self::SpawnSampleChop(_)
            | Self::ReplaceSampleChopSteps(_)
            | Self::UpdateSampleChopParams(_)
            | Self::ApplyCompletionItem(_)
            | Self::AssignModulator { .. }
            | Self::SetModDepth { .. }
            | Self::RemoveModulator { .. }
            | Self::DeleteAutomationPoint { .. }
            | Self::SetTempoNodeCurve { .. }
            | Self::DeleteTempoNode { .. }
            | Self::SetSceneFollowAction { .. }
            | Self::RouteTrackToBus(_)
            | Self::SetTrackStereoWidth(_)
            | Self::SetTrackPhaseInvert(_)
            | Self::SetTrackSendPreFader(_)
            | Self::SaveUserDevicePreset(_)
            | Self::DeleteUserDevicePreset(_)
            | Self::ListUserDevicePresets
            | Self::SaveUserSongPreset(_)
            | Self::DeleteUserSongPreset(_)
            | Self::ListUserSongPresets
            | Self::ApplyDevicePreset(_)
            | Self::ToggleDeviceBypass(_)
            | Self::UpsertUserMacro(_)
            | Self::RenameUserMacro(_)
            | Self::RemoveUserMacro(_)
            | Self::CreateEmptyLaneClip { .. }
            | Self::SwapTrackInstrument(_)
            | Self::GroupTracksIntoFolderBus(_)
            | Self::UngroupFolderBus(_)
            | Self::RemoveTrackFromFolderBus(_)
            | Self::SetTracksColor(_)
            | Self::DeleteTracks(_)
            | Self::UnmuteAllTracks
            | Self::CreateSectionVariation(_)
            | Self::UnfreezeTrack(_)
            | Self::UpsertMeterChange(_)
            | Self::DeleteMeterChange(_)
            | Self::CommitSessionRecording(_)
            | Self::BakePunchInFxAtBeat(_)
            | Self::LaunchClipSlot(_)
            | Self::LaunchScene(_)
            | Self::StopClipTrack(_)
            | Self::MorphToSection(_)
            | Self::BackToArrangement(_)
            | Self::SetPunchInPad(_)
            | Self::UpsertPolyphonicNote(_)
            | Self::UpdatePolyphonicNoteFields(_)
            | Self::RemovePolyphonicNote(_)
            | Self::SyncPolyphonicStep(_)
            | Self::SetMelodicGridDivision(_)
            | Self::SetStepMicroTimingNudge(_)
            | Self::SetStepMelodicRatchet(_)
            | Self::RecordPolyphonicMidiNotes(_)
            | Self::SetDrumPatternBars(_)
            | Self::SetExtendedDrumStep(_)
            | Self::SetDrumStepFlam(_)
            | Self::SetDrumPatternSwing(_)
            | Self::SetDrumGrooveTemplate(_)
            | Self::BindDrumRackPadSample(_)
            | Self::SetDrumRackPadParam(_)
            | Self::SetSessionRecordingArmed(_)
            | Self::MovePolyphonicNotes(_)
            | Self::DeletePolyphonicNotes(_)
            | Self::ResizePolyphonicNotes(_)
            | Self::PastePolyphonicNotes(_)
            | Self::HumanizeMelodicSequence(_)
            | Self::StrumMelodicSequence(_)
            | Self::LegatoMelodicSequence(_)
            | Self::ApplyExpressionCurveToSequence(_)
            | Self::NoteOff(_)
            | Self::SetCellFollowAction(_)
            | Self::UpdateTrackEqBand(_)
            | Self::ListProjects
            | Self::CreateProject(_)
            | Self::SwitchProject(_)
            | Self::SaveProjectAs(_)
            | Self::RenameProject(_)
            | Self::DeleteProject(_)
            | Self::ImportTonaFile(_)
            | Self::GetHoverInfo(_)
            | Self::GetDefinitionSpan(_)
            | Self::RebaseClientPendingEdits(_)
            | Self::PasteArrangementClip(_)
            | Self::SetClipColor(_)
            | Self::RenameArrangementClip(_)
            | Self::AddSection(_)
            | Self::RenameSection(_)
            | Self::DeleteSection(_)
            | Self::ResizeSection(_)
            | Self::DuplicateSection(_)
            | Self::ReorderSections(_)
            | Self::AddWarpMarker(_)
            | Self::MoveWarpMarker(_)
            | Self::RemoveWarpMarker(_)
            | Self::SetClipCrossfade(_)
            | Self::GetClipWarpMarkers
            | Self::UnrecognizedEvent => false,
        }
    }

    /// Collects all track/sequence/pattern targets mutated by this event for server-side
    /// track-lock and `// role_lock:` enforcement.
    ///
    /// Span- and file-diff events (`ApplySurgicalEdit`, `ApplyWorkspaceFileEdit`,
    /// `CommitAgentMutation` with `mutated_source: Some(..)`) are handled separately by the
    /// diff-based lock checker.
    pub fn collect_track_lock_targets<'a>(&'a self, targets: &mut DomainEventTrackTargets<'a>) {
        match self {
            Self::SetTrackRoleLock(p) => {
                targets.push_track(&p.track_id);
                targets.updating_only_role_lock = true;
            }
            Self::SetTrackMix { track_id, .. }
            | Self::SetTrackMixDb { track_id, .. }
            | Self::SetTrackColor { track_id, .. }
            | Self::SetTrackVolume { track_id, .. }
            | Self::SetTrackPan { track_id, .. }
            | Self::SetTrackSend { track_id, .. }
            | Self::SetTrackOutputBus { track_id, .. }
            | Self::ToggleTrackMute { track_id, .. }
            | Self::SplitArrangementClip { track_id, .. }
            | Self::TrimArrangementClip { track_id, .. }
            | Self::SlipArrangementClip { track_id, .. }
            | Self::UpdateClipFade { track_id, .. }
            | Self::UpdateClipGainAndTension { track_id, .. }
            | Self::SetClipMuted { track_id, .. }
            | Self::DuplicateArrangementClip { track_id, .. }
            | Self::UpdateClipAutomationPoint { track_id, .. }
            | Self::CycleClipAutomationCurve { track_id, .. }
            | Self::BounceInPlace { track_id, .. }
            | Self::RenderCompTakes { track_id, .. }
            | Self::SetTrackArm { track_id, .. }
            | Self::DeleteTrack { track_id, .. }
            | Self::RenameTrack { track_id, .. }
            | Self::DuplicateTrack { track_id, .. }
            | Self::ReorderTrack { track_id, .. }
            | Self::UpdateAudioClipProperties { track_id, .. }
            | Self::SetTrackWaveform { track_id, .. }
            | Self::AssignModulator { track_id, .. }
            | Self::SetModDepth { track_id, .. }
            | Self::RemoveModulator { track_id, .. }
            | Self::DeleteAutomationPoint { track_id, .. }
            | Self::CreateEmptyLaneClip { track_id, .. } => targets.push_track(track_id),

            Self::SetSidechainSource { target_track, .. } => targets.push_track(target_track),

            Self::MoveArrangementClip {
                track_id,
                target_track_id,
                ..
            } => {
                targets.push_track(track_id);
                targets.push_track_opt(target_track_id.as_deref());
            }

            Self::SpawnTrackFile {
                track_id,
                file_path,
                ..
            } => {
                targets.push_track(track_id);
                targets.push_track(file_path);
            }

            Self::ResolveMergeConflict { file_path, .. } => targets.push_track(file_path),

            Self::ResolveMusicalConflict {
                track_id,
                file_path,
                ..
            } => {
                targets.push_track_opt(track_id.as_deref());
                targets.push_track_opt(file_path.as_deref());
            }

            Self::CommitAgentMutation {
                mutated_source: None,
                track_id,
                ..
            }
            | Self::PlaceAudioClipOnTimeline { track_id, .. }
            | Self::ConsolidateSelection { track_id, .. } => {
                targets.push_track_opt(track_id.as_deref());
            }

            Self::PlaceMultiStemAudioClips { stems, .. } => {
                for stem in stems {
                    targets.push_track_opt(stem.target_track.as_deref());
                }
            }

            Self::CutSelection {
                track_id, items, ..
            }
            | Self::PasteSelection {
                track_id, items, ..
            }
            | Self::DeleteSelection {
                track_id, items, ..
            } => {
                targets.push_track_opt(track_id.as_deref());
                for item in items {
                    targets.push_track_opt(item.track_id.as_deref());
                    targets.push_track_opt(item.target_track_id.as_deref());
                }
            }

            Self::BatchClipMutations { mutations } => {
                for m in mutations {
                    targets.push_track(&m.track_id);
                    targets.push_track_opt(m.target_track_id.as_deref());
                }
            }

            Self::UpsertAutomationPoint(p) => targets.push_track_opt(p.track_id.as_deref()),
            Self::UpdateClipProperties(p) => targets.push_track(&p.track_id),
            Self::SetTrackAdsr(p) => targets.push_track(&p.track_id),
            Self::SetTrackEqLowShelf(p) => targets.push_track(&p.track_id),
            Self::SetTrackFilterCutoffResonance(p) => targets.push_track(&p.track_id),
            Self::SetTrackWavetable2D(p) => targets.push_track(&p.track_id),
            Self::SetTrackDrive(p) => targets.push_track(&p.track_id),
            Self::SetTrackReverb2D(p) => targets.push_track(&p.track_id),
            Self::SetTrackSampleReverse(p) => targets.push_track(&p.track_id),
            Self::SetTrackMacroRackMode(p) => targets.push_track(&p.track_id),
            Self::CommitTouchAutomationEnvelope(p) => targets.push_track(&p.track_id),
            Self::CommitXyMorphPad(p) => targets.push_track(&p.track_id),
            Self::CaptureRetroactiveMidi(p) => targets.push_track(&p.track_id),
            Self::RouteTrackToBus(p) => targets.push_track(&p.track_id),
            Self::SetTrackStereoWidth(p) => targets.push_track(&p.track_id),
            Self::SetTrackPhaseInvert(p) => targets.push_track(&p.track_id),
            Self::SetTrackSendPreFader(p) => targets.push_track(&p.track_id),
            Self::SwapTrackInstrument(p) => targets.push_track(&p.track_id),
            Self::RemoveTrackFromFolderBus(p) => targets.push_track(&p.track_id),
            Self::FreezeTrack(p) => targets.push_track(&p.track_id),
            Self::UnfreezeTrack(p) => targets.push_track(&p.track_id),
            Self::SetCellFollowAction(p) => targets.push_track(&p.track_id),
            Self::UpdateTrackEqBand(p) => targets.push_track(&p.track_id),
            Self::SetClipColor(p) => targets.push_track(&p.track_id),
            Self::RenameArrangementClip(p) => targets.push_track(&p.track_id),
            Self::AddWarpMarker(p) | Self::MoveWarpMarker(p) | Self::RemoveWarpMarker(p) => {
                targets.push_track(&p.track_id);
            }
            Self::SetClipCrossfade(p) => targets.push_track(&p.track_id),

            Self::PasteArrangementClip(p) => {
                targets.push_track(&p.track_id);
                targets.push_track_opt(p.target_track_id.as_deref());
            }
            Self::ApplyDevicePreset(p) => {
                targets.push_track_opt(p.track_id.as_deref());
                targets.push_track_opt(p.track_name.as_deref());
            }
            Self::ToggleDeviceBypass(p) => {
                targets.push_track_opt(p.track_id.as_deref());
                targets.push_track_opt(p.track_name.as_deref());
            }
            Self::ApplyCompletionItem(p) => targets.push_track_opt(p.relative_path.as_deref()),
            Self::RecordPolyphonicMidiNotes(p) => {
                if !p.notes.is_empty() {
                    targets.record_midi_target = Some(RecordMidiSeqTarget {
                        seq_index: p.seq_index,
                        track_id: p.track_id.as_deref(),
                    });
                }
            }
            Self::SetSamplerBounds(p) => targets.push_track(&p.instrument_id),
            Self::SpawnSampleChop(p) => targets.push_track(&p.instrument_id),
            Self::ReplaceSampleChopSteps(p) => targets.push_track(&p.instrument_id),
            Self::UpdateSampleChopParams(p) => targets.push_track(&p.instrument_id),
            Self::SliceSampleToDrumPattern(p) => targets.push_track(&p.sample_var),
            Self::BindDrumRackPadSample(p) => targets.push_track(&p.rack_id),
            Self::SetDrumRackPadParam(p) => targets.push_track(&p.rack_id),
            Self::UngroupFolderBus(p) => targets.push_track(&p.bus_id),
            Self::GroupTracksIntoFolderBus(p) => {
                targets.push_track(&p.bus_name);
                targets.push_track_opt(p.track_id.as_deref());
                for child in &p.child_tracks {
                    targets.push_track(child);
                }
            }
            Self::SetTracksColor(p) => {
                for tid in &p.track_ids {
                    targets.push_track(tid);
                }
            }
            Self::DeleteTracks(p) => {
                for tid in &p.track_ids {
                    targets.push_track(tid);
                }
            }
            Self::CommitSessionRecording(p) => {
                for span in &p.spans {
                    targets.push_track(&span.track_name);
                }
            }

            Self::SetPianoRollStepLock(p) => targets.seq_indices.push(p.seq_index),
            Self::UpsertPolyphonicNote(p) => targets.seq_indices.push(p.seq_index),
            Self::UpdatePolyphonicNoteFields(p) => targets.seq_indices.push(p.seq_index),
            Self::RemovePolyphonicNote(p) => targets.seq_indices.push(p.seq_index),
            Self::SyncPolyphonicStep(p) => targets.seq_indices.push(p.seq_index),
            Self::SetMelodicGridDivision(p) => targets.seq_indices.push(p.seq_index),
            Self::SetStepMicroTimingNudge(p) => targets.seq_indices.push(p.seq_index),
            Self::SetStepMelodicRatchet(p) => targets.seq_indices.push(p.seq_index),
            Self::MovePolyphonicNotes(p) => targets.seq_indices.push(p.seq_index),
            Self::DeletePolyphonicNotes(p) => targets.seq_indices.push(p.seq_index),
            Self::ResizePolyphonicNotes(p) => targets.seq_indices.push(p.seq_index),
            Self::PastePolyphonicNotes(p) => targets.seq_indices.push(p.seq_index),
            Self::HumanizeMelodicSequence(p) => targets.seq_indices.push(p.seq_index),
            Self::StrumMelodicSequence(p) => targets.seq_indices.push(p.seq_index),
            Self::LegatoMelodicSequence(p) => targets.seq_indices.push(p.seq_index),
            Self::ApplyExpressionCurveToSequence(p) => targets.seq_indices.push(p.seq_index),

            Self::SetDrumPatternBars(p) => targets.pattern_indices.push(p.pattern_index),
            Self::SetExtendedDrumStep(p) => targets.pattern_indices.push(p.pattern_index),
            Self::SetDrumStepFlam(p) => targets.pattern_indices.push(p.pattern_index),
            Self::SetDrumPatternSwing(p) => targets.pattern_indices.push(p.pattern_index),

            // Diff-based lock checks handled directly by `check_bridge_command_track_locks`,
            // plus read-only, audition, transport, comment, global, and project-level events.
            Self::ApplySurgicalEdit { .. }
            | Self::ApplyWorkspaceFileEdit { .. }
            | Self::CommitAgentMutation {
                mutated_source: Some(_),
                ..
            }
            | Self::SetMasterVolume { .. }
            | Self::SetBpm { .. }
            | Self::SetQuantizedLaunch { .. }
            | Self::ToggleTrackSolo { .. }
            | Self::UpsertTempoNode { .. }
            | Self::AddCommentPin { .. }
            | Self::ReplyCommentPin { .. }
            | Self::SetCommentPinResolved { .. }
            | Self::SavePreferences { .. }
            | Self::RegisterSampleCasAsset { .. }
            | Self::JjUndo
            | Self::Redo
            | Self::JjRestoreOp { .. }
            | Self::JjForkProject { .. }
            | Self::JjCreateKeyframeSnapshot { .. }
            | Self::JjCreateNamedSnapshot { .. }
            | Self::JjCheckoutRevision { .. }
            | Self::DiffJjCommits { .. }
            | Self::ApplyDeepLink { .. }
            | Self::MergeJjCommits { .. }
            | Self::AuditionMergeConflictSide { .. }
            | Self::PreviewStyleMutation { .. }
            | Self::CopySelection { .. }
            | Self::SelectAll { .. }
            | Self::ToggleMetronome { .. }
            | Self::PlayTestTone { .. }
            | Self::GetMusicalConflicts
            | Self::AudioRouteEvent { .. }
            | Self::JjImportSyncBundle { .. }
            | Self::ResetProjectToStarter
            | Self::StartTakeRecording { .. }
            | Self::StopTakeRecording { .. }
            | Self::SetScale { .. }
            | Self::SetLoopRegion { .. }
            | Self::SetTimeSignature { .. }
            | Self::UpsertMarker { .. }
            | Self::DeleteMarker { .. }
            | Self::SetProjectSwing(_)
            | Self::SetMasterLimiter(_)
            | Self::SetVideoShaderParam(_)
            | Self::UpdateVideoOutStage(_)
            | Self::SetTempoNodeCurve { .. }
            | Self::DeleteTempoNode { .. }
            | Self::SetSceneFollowAction { .. }
            | Self::SaveUserDevicePreset(_)
            | Self::DeleteUserDevicePreset(_)
            | Self::ListUserDevicePresets
            | Self::SaveUserSongPreset(_)
            | Self::DeleteUserSongPreset(_)
            | Self::ListUserSongPresets
            | Self::UpsertUserMacro(_)
            | Self::RenameUserMacro(_)
            | Self::RemoveUserMacro(_)
            | Self::UnmuteAllTracks
            | Self::CreateSectionVariation(_)
            | Self::UpsertMeterChange(_)
            | Self::DeleteMeterChange(_)
            | Self::BakePunchInFxAtBeat(_)
            | Self::LaunchClipSlot(_)
            | Self::LaunchScene(_)
            | Self::StopClipTrack(_)
            | Self::MorphToSection(_)
            | Self::BackToArrangement(_)
            | Self::SetPunchInPad(_)
            | Self::SetDrumGrooveTemplate(_)
            | Self::SetSessionRecordingArmed(_)
            | Self::NoteOff(_)
            | Self::ListProjects
            | Self::CreateProject(_)
            | Self::SwitchProject(_)
            | Self::SaveProjectAs(_)
            | Self::RenameProject(_)
            | Self::DeleteProject(_)
            | Self::ImportTonaFile(_)
            | Self::ExportFlacAudio(_)
            | Self::ExportStemsZip(_)
            | Self::GetHoverInfo(_)
            | Self::GetDefinitionSpan(_)
            | Self::RebaseClientPendingEdits(_)
            | Self::AddSection(_)
            | Self::RenameSection(_)
            | Self::DeleteSection(_)
            | Self::ResizeSection(_)
            | Self::DuplicateSection(_)
            | Self::ReorderSections(_)
            | Self::GetClipWarpMarkers
            | Self::UnrecognizedEvent => {}
        }
    }
}
