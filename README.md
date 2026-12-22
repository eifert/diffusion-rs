# diffusion-rs
[![Latest version](https://img.shields.io/crates/v/diffusion-rs.svg)](https://crates.io/crates/diffusion-rs)
[![Documentation](https://docs.rs/diffusion-rs/badge.svg)](https://docs.rs/diffusion-rs)

Rust bindings to <https://github.com/leejet/stable-diffusion.cpp>

## Features Matrix
| | Windows | Mac | Linux |
| --- | :---: | :---: | :---: |
|vulkan| ✅️ | ✅️ | ✅️ |
|metal| - | ✅️ | - |
|cuda| ✅️ | - | ✅️ |
|rocm| ❔ | - | ⛓️‍💥 |
|sycl| ❔ | - | ✅️ |

✅️: Working

❔: Not tested

❌: See this [cargo issue](https://github.com/rust-lang/cargo/issues/15137)

⛓️‍💥 : Issues when linking libraries

## Usage 
``` rust no_run
use diffusion_rs::{api::gen_img, preset::{Preset,PresetBuilder}};
let (config, mut model_config) = PresetBuilder::default()
            .preset(Preset::SDXLTurbo1_0)
            .prompt("a lovely duck drinking water from a bottle")
            .build()
            .unwrap();
gen_img(&config, &mut model_config).unwrap();
```

## DGL Scripts

Advanced and DGL-only workflows (such as Kandinsky ImageSR 2.0) run through [`DglContext`](src/api/dgl.rs):

```rust no_run
use diffusion_rs::api::{DglContext, DglInput, dgl_check};

dgl_check(script, true)?;
let mut dgl = DglContext::new()?;
let result = dgl.run(script, &[DglInput::image("input", img)])?;
```

See the upstream `stable-diffusion.cpp` DGL documentation and templates (also included under `sys/stable-diffusion.cpp/`):

- [DGL guide](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/dgl/README.md)
- [DGL templates](https://github.com/leejet/stable-diffusion.cpp/tree/master/dgl-templates) (including [Kandinsky ImageSR 2.0](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/models/kandinsky_imagesr.md))

## Troubleshooting

* Something other than Windows/Linux isn't working!
    * I don't have a way to test these platforms, so I can't really help you.
    * If you can fix the issue, please open a PR!
