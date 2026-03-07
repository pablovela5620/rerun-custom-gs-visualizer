//! Native binary entry point.
//!
//! This file intentionally stays small: parse CLI args, install viewer/runtime plumbing, and hand
//! off to [`gsplat_rerun::app`].

use clap::Parser as _;

#[global_allocator]
// The viewer allocates heavily while loading scenes and growing GPU buffers, so the binary keeps a
// fast allocator configured globally.
static GLOBAL: re_memory::AccountingAllocator<mimalloc::MiMalloc> =
    re_memory::AccountingAllocator::new(mimalloc::MiMalloc);

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Rerun expects to own the native event loop. Everything below is startup glue.
    let args = gsplat_rerun::app::CliArgs::parse();
    let main_thread_token = re_viewer::MainThreadToken::i_promise_i_am_on_the_main_thread();

    re_log::setup_logging();
    re_crash_handler::install_crash_handlers(re_viewer::build_info());

    gsplat_rerun::app::launch_app(main_thread_token, args)
}
