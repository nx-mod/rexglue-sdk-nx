# ReXGlue on the Nintendo Switch

This fork keeps ReXGlue as it is and adds a Switch backend. The `switch` branch is the default, the
other branches follow upstream.

| Path | What |
|---|---|
| `src/base/switch/` | Memory, threads, fibers, faults, clock and paths on Horizon |
| `src/apu/switch/`, `src/hid/switch/`, `src/ui/switch/` | Sound, controllers and the window |
| `src/x360/deko/`, `src/ui/deko3d/` | The deko3d renderer and its presentation |
| `thirdparty/uam/` | The shader compiler that runs on the console, with our patches |
| `switch/overlay/` | FFmpeg configuration for the Switch |

A fix that helps every game goes in the SDK. Anything about one game goes in that game's repository.

## Building

After cloning, fetch what a Switch build needs:

```sh
python tools/switch_setup.py
```

It inits the submodules a Switch build uses, fetches SPIRV-Cross at a fixed commit and lays the FFmpeg
configuration over its submodule. Then configure the game with devkitA64 and
`-DREXGLUE_PLATFORM_SWITCH=ON -DREXGLUE_SWITCH_DEKO3D=ON`.

The Switch cannot run the code generator. Build `rexglue` for the computer first
(`-DREXGLUE_TOOLS_ONLY=ON`), and run `rexglue codegen` before the Switch build.

`REXGLUE_DUMP_IMAGE=<file> rexglue codegen <manifest>` also writes the decrypted game image, for tools
that read its data.
