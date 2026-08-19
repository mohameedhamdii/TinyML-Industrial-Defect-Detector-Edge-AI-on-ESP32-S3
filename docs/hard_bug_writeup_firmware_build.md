# Hard Bug Writeup: Getting the firmware to actually compile

Unlike the other writeup in this folder (a Python import-order bug), this
one covers a full session of bringing the ESP-IDF build up for the first
time against the real toolchain and real target. Five distinct bugs,
found only because the code was actually compiled rather than reviewed --
kept together because they're one continuous debugging arc, not five
unrelated incidents.

## Starting point

The firmware had never been built. ESP-IDF's normal toolchain host
(`dl.espressif.com`) and its Component Registry (`components.espressif.com`)
were both unreachable from the build environment -- everything else
(`github.com`, `pypi.org`) was fine. Two options: give up on a real build
and ship code that had only been read, not compiled, or route around it.
Routed around it.

## Bug 1: Toolchain install partially failed on the Python constraints file

**Symptom:** `install.sh esp32s3` downloaded the entire Xtensa/RISC-V
toolchain successfully (it turns out these mirror through GitHub releases,
not just `dl.espressif.com`), then failed on the last step: fetching
`espidf.constraints.v5.3.txt` to pin Python package versions.

**Fix:** `IDF_PYTHON_CHECK_CONSTRAINTS=no` skips that file entirely and
lets pip resolve versions normally from PyPI. Not the default recommended
setup, but fine for a from-scratch environment with no prior conflicting
installs.

## Bug 2: `telemetry`'s unconditional `REQUIRES esp_wifi` pulled in gigabytes of unrelated submodules

**Symptom:** `idf.py set-target` started recursively cloning
`components/openthread/lib` -- a large prebuilt-library submodule for a
wireless mesh protocol this project doesn't use at all -- and the sandbox
ran out of disk space mid-clone.

**Root cause:** `firmware/components/telemetry/CMakeLists.txt` had
`REQUIRES esp_wifi nvs_flash esp_event` unconditionally, even though
`telemetry.c`'s actual WiFi calls are compiled out by `#ifdef
CONFIG_ENABLE_TELEMETRY` (which is unset by default). CMake's `REQUIRES`
doesn't know about C preprocessor guards -- it pulls in the whole
dependency subtree (`esp_wifi` -> `wpa_supplicant` -> `openthread` and
friends) regardless of whether any of that code path is ever compiled in.

**Fix:** Made `REQUIRES` itself conditional on `CONFIG_ENABLE_TELEMETRY`
via a plain `if()/set()` in CMake (not a generator expression -- see the
comment in that file for why `$<BOOL:...>` doesn't work here; `REQUIRES`
is resolved by ESP-IDF's own dependency graph pass, before CMake generator
expressions are ever evaluated). This is a real fix, not a workaround --
it means the default offline build genuinely doesn't link WiFi/BT/Thread
code, matching what the plan's §2 standalone-mode requirement actually
intends. Worth knowing even outside this project: an unconditional
`REQUIRES` on an optional feature's real dependencies costs every build,
not just the ones that use the feature.

## Bug 3: `firmware/model` wasn't a discoverable component

**Symptom:** `Failed to resolve component 'model'`.

**Root cause:** ESP-IDF only auto-discovers components under `components/`
and `main/` by default. The model header component lived at
`firmware/model/`, a sibling directory -- invisible to the build unless
explicitly added via `EXTRA_COMPONENT_DIRS`.

**Fix:** Moved it to `firmware/components/model/`. Simpler than adding a
build-system exception for one directory, and matches where every other
component already lives.

## Bug 4: two silently-missing transitive dependencies

**Symptom:** `esp32-camera` failed with `jpeg_decoder.h: No such file or
directory`; later, `esp-tflite-micro` failed the same way on `esp_nn.h`.

**Root cause:** Both are real components (`espressif/esp_jpeg` and
`espressif/esp-nn`) that the IDF Component Registry would normally
resolve and link in automatically from each package's `idf_component.yml`
manifest. Since the registry was unreachable, those manifests had been
removed (see Bug 5's context) and nothing else declared these as
dependencies -- so the include paths silently weren't there until the
compiler actually tried to use them.

**Fix:** Found both on GitHub (`esp_jpeg` lives in the
`espressif/idf-extra-components` monorepo, fetched via a sparse
checkout to avoid pulling the whole thing), vendored them into
`firmware/components/`, and added them to the relevant `REQUIRES` lists
by hand.

## Bug 5: a trailing `\` inside a `//` comment, and `constexpr` in a `.c` file

Two small, unrelated bugs that both only show up under a real compiler:

- A placeholder header had a `//`-comment example command that wrapped
  onto a second line with a trailing `\`. C/C++ line-splicing happens
  *before* comment parsing, so the backslash silently merged the comment
  with the next line of actual code. `-Werror` turned the resulting
  warning into a hard failure.
- `labels.h` used `constexpr`, but it's `#include`d from both
  `main/app_main.c` (compiled as plain C, where `constexpr` isn't valid
  syntax at all) and `inference.cpp` (C++, where it's fine). The C
  compiler's error (`expected ';' before 'int'`) doesn't obviously point
  back to "you used a C++ keyword" -- it just looks like a syntax typo.

**Fix:** Removed the stray backslash. Rewrote `labels.h` to use `#define`
+ a plain array instead of `constexpr`, which is valid in both languages
-- and fixed the same pattern in `ml/convert_to_c_array.py`'s generator,
since it would have reproduced this exact failure for anyone who trained
a real model and regenerated the header.

## Result

`idf.py build` completes with exit code 0. `tinyml_defect_detector.bin`,
473 KB, well inside the 3 MB app partition. This was checked, not assumed.

## Takeaway for the interview answer (§10)

"None of these bugs were visible from reading the code -- they only show
up when you actually run the real toolchain against the real target. The
one I'd highlight is the `REQUIRES esp_wifi` issue: it's a good example of
a dependency that's 'correct' in the sense that the code technically needs
it under some config, but wrong in the sense that it silently costs every
build, including the 99% of builds that never touch that feature. Scoping
it to only compile in when actually enabled was the fix, not just making
the immediate error go away."
