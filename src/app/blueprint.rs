//! Startup blueprint helpers for the embedded Rerun viewer.

use re_log_types::{BlueprintActivationCommand, LogMsg};
use re_sdk_types::blueprint::archetypes::{
    Background, ContainerBlueprint, EyeControls3D, LineGrid3D, PanelBlueprint, SpatialInformation,
    TimePanelBlueprint, ViewBlueprint, ViewContents, ViewportBlueprint,
};
use re_sdk_types::blueprint::components::{
    ActiveTab, AutoLayout, AutoViews, BackgroundKind, ContainerKind, PanelState, RootContainer,
    ViewClass, ViewOrigin,
};
use re_sdk_types::components::{Color as BlueprintColor, Name, Position3D, Vector3D, Visible};
use re_sdk_types::datatypes::{
    Bool, EntityPath as BlueprintEntityPath, Rgba32, Uuid as BlueprintUuid,
};

use crate::app::cli::APP_ID;
use crate::camera_preset::CameraPreset;
use crate::scene::WORLD_ROOT;

const STARTUP_VIEW_ID_STR: &str = "11111111-1111-1111-1111-111111111111";
const STARTUP_VIEW_ID_BYTES: [u8; 16] = [0x11; 16];
const STARTUP_CONTAINER_ID_STR: &str = "22222222-2222-2222-2222-222222222222";
const STARTUP_CONTAINER_ID_BYTES: [u8; 16] = [0x22; 16];

pub(super) fn startup_view_id() -> re_viewer_context::ViewId {
    re_viewer_context::ViewId::from_bytes(STARTUP_VIEW_ID_BYTES)
}

pub(super) fn send_startup_blueprint(
    recording: &rerun::RecordingStream,
    preset: Option<&CameraPreset>,
) -> anyhow::Result<()> {
    // The viewer always starts from a known Spatial3D blueprint so screenshots, benchmarks, and
    // Brush comparisons share the same panel/layout state.
    let (blueprint, storage) = re_sdk::RecordingStreamBuilder::new(APP_ID)
        .blueprint()
        .memory()?;
    blueprint.set_time_sequence("blueprint", 0);

    let view_path = format!("view/{STARTUP_VIEW_ID_STR}");
    blueprint.log(
        format!("{view_path}/ViewContents"),
        &ViewContents::new(["$origin/**"]),
    )?;
    blueprint.log(
        view_path.as_str(),
        &ViewBlueprint::new(ViewClass("3D".into()))
            .with_display_name(Name("Scene".into()))
            .with_space_origin(ViewOrigin(WORLD_ROOT.into()))
            .with_visible(Visible(Bool(true))),
    )?;
    blueprint.log(
        format!("{view_path}/Background"),
        &Background::new(BackgroundKind::SolidColor).with_color(BlueprintColor(Rgba32(0x000000ff))),
    )?;
    blueprint.log(
        format!("{view_path}/LineGrid3D"),
        &LineGrid3D::new().with_visible(false),
    )?;
    blueprint.log(
        format!("{view_path}/SpatialInformation"),
        &SpatialInformation::update_fields()
            .with_show_axes(false)
            .with_show_bounding_box(false),
    )?;

    if let Some(preset) = preset {
        blueprint.log(
            format!("{view_path}/EyeControls3D"),
            &EyeControls3D::new()
                .with_position(Position3D::new(
                    preset.position[0],
                    preset.position[1],
                    preset.position[2],
                ))
                .with_look_target(Position3D::new(
                    preset.look_target[0],
                    preset.look_target[1],
                    preset.look_target[2],
                ))
                .with_eye_up(Vector3D(re_sdk_types::datatypes::Vec3D(preset.up))),
        )?;
    }

    let container_path = format!("container/{STARTUP_CONTAINER_ID_STR}");
    blueprint.log(
        container_path.as_str(),
        &ContainerBlueprint::new(ContainerKind::Tabs)
            .with_contents([view_path.as_str()])
            .with_active_tab(ActiveTab(BlueprintEntityPath::from(view_path.as_str())))
            .with_visible(Visible(Bool(true))),
    )?;
    blueprint.log(
        "viewport",
        &ViewportBlueprint::new()
            .with_root_container(RootContainer(BlueprintUuid {
                bytes: STARTUP_CONTAINER_ID_BYTES,
            }))
            .with_auto_layout(AutoLayout(Bool(false)))
            .with_auto_views(AutoViews(Bool(false))),
    )?;
    blueprint.log(
        "blueprint_panel",
        &PanelBlueprint::new().with_state(PanelState::Hidden),
    )?;
    blueprint.log(
        "selection_panel",
        &PanelBlueprint::new().with_state(PanelState::Hidden),
    )?;
    blueprint.log(
        "time_panel",
        &TimePanelBlueprint::new().with_state(PanelState::Collapsed),
    )?;

    let msgs = storage.take();
    let blueprint_id = blueprint_store_id(&msgs)?;
    recording.send_blueprint(
        msgs,
        BlueprintActivationCommand {
            blueprint_id,
            make_active: true,
            make_default: true,
        },
    );

    Ok(())
}

fn blueprint_store_id(msgs: &[LogMsg]) -> anyhow::Result<re_log_types::StoreId> {
    msgs.first()
        .and_then(|msg| match msg {
            LogMsg::SetStoreInfo(info) => Some(info.info.store_id.clone()),
            _ => None,
        })
        .ok_or_else(|| anyhow::anyhow!("blueprint stream did not contain store info"))
}
