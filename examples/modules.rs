//! Load a JavaScript module from a fixed set of sources without filesystem access.
use ecmar::{EcmaError, EcmaResult, ModuleLoader, Realm};

struct Sources;

impl ModuleLoader for Sources {
    fn resolve(&self, specifier: &str, referrer: &str) -> EcmaResult<String> {
        match (referrer, specifier) {
            ("main.js", "./version.js") => Ok("version.js".into()),
            _ => Err(EcmaError::ReferenceError(format!(
                "Unknown import {specifier} from {referrer}"
            ))),
        }
    }

    fn load(&self, resolved: &str, import_type: Option<&str>) -> EcmaResult<String> {
        match (resolved, import_type) {
            ("version.js", None) => Ok("export const name = 'ecmar';".into()),
            _ => Err(EcmaError::ReferenceError(format!(
                "Unsupported module {resolved}"
            ))),
        }
    }
}

fn main() -> EcmaResult<()> {
    let mut realm = Realm::new()?;
    realm.set_module_loader(Some(Box::new(Sources)));
    realm.eval_module(
        "main.js",
        "import { name } from './version.js'; console.log(name);",
    )?;
    for entry in realm.console_output() {
        println!("{}", entry.message);
    }
    Ok(())
}
