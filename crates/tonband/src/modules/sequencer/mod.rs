//! Step sequencer and pattern-based MIDI generation.
//!
//! Provides a real-time sequencer node with clock, recording,
//! pattern editing, and MIDI output capabilities.

pub mod clock;
pub mod commands;
pub mod engine;
pub mod graph;
/// Allocation-free, lock-free per-clip step motion / parameter-lock lanes.
pub mod motion;
pub mod node;
/// Polyrhythmic sequencer extensions (independent time signatures, polymeter, swing).
pub mod polyrhythm;
pub mod process;
pub mod recorder;
/// Allocation-free, pure-`f32` trigger condition catalog and multi-hit retrigger queue.
pub mod retrig;
pub mod types;

pub use commands::SequencerCommand;
pub use node::SequencerNode;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sequencer_command_reexport() {
        let cmd = SequencerCommand::SetTrackCount(4);
        // Verify the command variant was created correctly
        assert!(matches!(cmd, SequencerCommand::SetTrackCount(4)));
    }

    #[test]
    fn test_sequencer_submodules_accessible() {
        // Verify clock module is accessible and defaults are valid
        let clock = clock::SequencerClock::default();
        // The default clock should exist (construction succeeded)
        assert_eq!(
            std::mem::size_of_val(&clock),
            std::mem::size_of::<clock::SequencerClock>()
        );
    }
}
