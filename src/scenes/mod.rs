//! The scripted test scenes and the diagnostic logs. A scene file holds
//! what one FL_ switch turns on: its spawn (called from the battle
//! spawn in regiments.rs), the script that gives its orders and the log
//! that prints its numbers. logs.rs and shake.rs hold the logs any
//! battle can print.

use bevy::prelude::*;

pub(crate) mod archery;
pub(crate) mod arena;
pub(crate) mod charge;
pub(crate) mod direction;
pub(crate) mod fight;
mod form;
mod front;
pub(crate) mod join;
pub(crate) mod battlement;
pub(crate) mod loops;
mod logs;
mod orders;
pub(crate) mod pass;
pub(crate) mod path;
pub(crate) mod pile;
pub(crate) mod push;
pub(crate) mod retarget;
pub(crate) mod rout;
mod shake;
pub(crate) mod surround;
pub(crate) mod tower;

use archery::archery_log;
use arena::arena_log;
use charge::charge_test_log;
use direction::dir_test_log;
use form::test_form_script;
use front::test_front_script;
use join::join_test_log;
use logs::{disorder_log, melee_diag_log, room_log, straggler_log};
use orders::test_orders_script;
use pass::{pass_line_script, routpass_test_log};
use pile::pile_test_log;
use push::push_test_log;
use retarget::test_retarget_script;
use rout::rout_test_log;
use shake::shake_log;
use surround::surround_test_log;

/// Unit spacing inside a regiment block in the test scenarios' layouts.
const SPACING: f32 = crate::formation::BASE_SPACING;

/// The scenes' systems. Each returns at once unless its FL_ switch is
/// set; the path scenes register theirs in `path::PathTestPlugin`.
pub struct ScenesPlugin;

impl Plugin for ScenesPlugin {
    fn build(&self, app: &mut App) {
        use crate::game_state::ScriptSet;
        // On the sim tick. The scripts give orders, so they run one after
        // another; the logs only read and run after them.
        app.add_plugins(path::PathTestPlugin)
            .add_systems(FixedUpdate, crate::terrain::auto_test_craters.in_set(ScriptSet::Setup))
            .add_systems(
                FixedUpdate,
                (
                    test_front_script,
                    test_form_script,
                    test_orders_script,
                    test_retarget_script,
                    pass_line_script,
                    routpass_test_log,
                )
                    .chain()
                    .in_set(ScriptSet::Scenes),
            )
            .add_systems(
                FixedUpdate,
                (
                    surround_test_log,
                    rout_test_log,
                    dir_test_log,
                    arena_log,
                    charge_test_log,
                    pile_test_log,
                    melee_diag_log,
                    join_test_log,
                    push_test_log,
                    archery_log,
                    room_log,
                    shake_log,
                    straggler_log,
                    disorder_log,
                    tower::tower_logs,
                )
                    .in_set(ScriptSet::Logs),
            );
    }
}
