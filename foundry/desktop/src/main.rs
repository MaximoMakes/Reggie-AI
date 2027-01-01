#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
use std::{env, path::PathBuf, sync::Mutex, process::{Command, Stdio,Child}, io::{BufReader,BufRead}};
use tauri::{WebviewUrl,WebviewWindowBuilder,Manager};
#[cfg(windows)]
use std::os::windows::process::CommandExt;
struct Supervisor(Mutex<Child>);
impl Supervisor {
    fn stop(&self) {
        if let Ok(mut child)=self.0.lock() {
            // Signal the Python server over stdin. A Windows venv launcher can own a second process.
            drop(child.stdin.take());
            for _ in 0..60 {
                if matches!(child.try_wait(),Ok(Some(_))){return;}
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            let _=child.kill();let _=child.wait();
        }
    }
}
impl Drop for Supervisor {
    fn drop(&mut self) {
        if let Ok(child) = self.0.get_mut() { let _=child.kill(); let _=child.wait(); }
    }
}
fn root()->PathBuf {
    let mut p=env::current_exe().expect("Foundry executable"); p.pop();
    // Distribution files are always siblings of this binary.
    p
}
fn main(){
    tauri::Builder::default().setup(|app| {
        let home=root();
        let local=home.join(".venv/Scripts/python.exe");
        let linked=std::fs::read_to_string(home.join("python-path.txt")).ok().map(|s|PathBuf::from(s.trim())).filter(|p|p.is_absolute() && p.is_file());
        let exe=env::var_os("FOUNDRY_PYTHON").map(PathBuf::from).or_else(||if local.is_file(){Some(local.clone())}else{linked}).unwrap_or(local);
        let test=env::args().any(|arg|arg=="--self-test");
        let marker=home.join(format!("smoke-{}.ok",std::process::id()));
        let mut cmd=Command::new(exe);
        if test { let _=std::fs::remove_file(&marker);cmd.env("FOUNDRY_SMOKE",&marker); }
        #[cfg(windows)] cmd.creation_flags(0x08000000);
        let err=std::fs::OpenOptions::new().create(true).append(true).open(home.join("desktop.log"))?;
        let mut child=cmd.current_dir(&home).args(["-X","utf8","studio.py","--no-browser"])
            .env("FOUNDRY_SUPERVISED","1").stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(err).spawn()?;
        let mut line=String::new();
        let out=child.stdout.take().ok_or("server pipe")?;
        app.manage(Supervisor(Mutex::new(child)));
        BufReader::new(out).read_line(&mut line)?;
        let port:u16=line.trim().strip_prefix("Foundry is running at http://127.0.0.1:").ok_or("server failed; see desktop.log")?.parse()?;
        let url=format!("http://127.0.0.1:{port}/").parse()?;
        let chat=env::var("REGGIE_VIEW").as_deref()==Ok("chat");
        let title=if chat {"Reggie Chat"} else {"Reggie Foundry"};
        WebviewWindowBuilder::new(app,"main",WebviewUrl::External(url))
           .title(title).inner_size(1320.,900.).min_inner_size(if chat {380.} else {840.},if chat {460.} else {610.})
           .visible(!test).data_directory(home.join("webview-data")).disable_drag_drop_handler()
           .on_navigation(move |url| url.scheme()=="http" && url.host_str()==Some("127.0.0.1") && url.port()==Some(port))
           .build()?;
        if test {
            let handle=app.handle().clone();
            std::thread::spawn(move || {
                for _ in 0..500 {
                    std::thread::sleep(std::time::Duration::from_millis(100));
                    if marker.is_file(){ handle.state::<Supervisor>().stop();handle.exit(0);return; }
                }
                handle.state::<Supervisor>().stop();handle.exit(4);
            });
        }
        Ok(())
    }).on_window_event(|window,event| {
        if let tauri::WindowEvent::Destroyed=event {window.state::<Supervisor>().stop();}
    }).run(tauri::generate_context!()).expect("Foundry startup failed");
}
