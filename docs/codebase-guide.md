# CoordsFinder codebase guide

CoordsFinder compiles screenshot observations into a search over coordinates and headings. Each rule directory owns its observation types, compiler, and matching code. The search coordinator builds jobs from rule outputs and combines their results.

```text
src/
  config/
    legacy.rs                 Java-only .conf compatibility
    schema_v2.rs              Serde TOML and JSON input types
    mod.rs                    Shared ranges and search settings
  rules/
    gradient/
      mod.rs                  Gradient input, rule validation, and compiled checks
      overworld.rs            Seed streams and Overworld material evaluation
    offsets/
      mod.rs                  Offset input, code masks, and matching
      lifting.rs              Exact offset compilation and column traversal
      legacy.rs               Legacy offset rows
    texture/
      mod.rs                  Vanilla, Sodium, and Bedrock samplers
      models.rs               Weighted model orientation tables
      faces.rs                V2 face compilation and matching
      optifine.rs             Natural Textures face hash and transforms
      constraints.rs          Weighted texture masks and scan settings
      legacy.rs               Legacy numeric texture rows and compilation
      cpu.rs                  Specialized CPU texture scans
      gpu.rs / search.wgsl     Texture pipeline, dispatch, and shader
  search/
    compile.rs                Formats, shared settings, and calls to rule compilers
    combined.rs               Composition of compiled checks and block errors
    plan.rs                   Lazy half-open spatial tile traversal
    mod.rs                    Search API, plans, and callbacks
  backend/
    cpu.rs                    CPU tile scheduling and callback serialization
    gpu.rs                    wgpu device lifecycle and buffer readback
  cli/
    mod.rs                    Arguments, stdin, and backend selection
    report.rs                 Summaries, progress, and streamed matches
```

## Input to execution

1. `Search::parse` detects the format and decodes it. V2 JSON and TOML share the same serde structs. Legacy input follows its own validation path.
2. The coordinator builds `SearchSettings` and passes each observation family to its own rule compiler. Each compiler validates its algorithm and produces checks for the requested headings.
3. The shared evaluator groups compiled checks by relative block position. A group fails if any check fails and contributes at most one mismatch. Each check evaluates the candidate position through its own rule.
4. Weighted face-only searches use the texture rule's CPU or wgpu kernel. Exact Java offset searches use the offset rule's lifting plan to enumerate columns. The coordinator streams matches from either route through the same callbacks.

The CLI uses the public `search::Search` API and the scanner types under `backend`. Legacy `.conf` files enter through the same `Search::load` and `Search::parse` methods as schema v2 input.

## Face masks

Minecraft netherrack chooses one of 16 weighted models. The X rotation is `90 * (index % 4)` and the Y rotation is `90 * (index / 4)`. X is applied first. All faces of that block share the model index. The table in `rules/texture/models.rs` records the visible clockwise quarter-turn for each world face.

A `CompiledRotation` stores a signed 32-bit XYZ offset and a 16-bit acceptance mask. Bit `i` accepts sample `i`. The compiler intersects masks for multiple faces of the same block and sorts the remaining masks by the number of accepted indices. Empty masks become forced block errors for that heading.

Vanilla-3 takes the high two bits of the 16-way sample for a four-entry model. Vanilla-1, Vanilla-2, Sodium-1, and Sodium-2 use the low two bits. Bedrock samples rotations directly and uses bits 0 through 3. The GPU filter layout is four 32-bit words for the three offsets and the mask.

OptiFine Natural Textures looks up the default setting for the block and world face. It hashes the position and world face side in X, Z, Y order, with Java signed shifts and wrapping integer arithmetic. Each world face has its own eight-state mask for the low three hash bits. Opposite texture turns on up and down faces account for which side of the block the screenshot viewer sees.

## Scheduling and rule composition

`search::plan` maps a work index to a tile without allocating the entire sequence. A tile is repeated for each heading. The CPU scheduler gives each work item to one worker and serializes match and progress callbacks. The wgpu backend uses `16 × 1 × 16` workgroups with up to 32 heights per invocation. If its 262,144-result buffer fills, it retries the affected tile in smaller disjoint tiles.

`rules::offsets` owns the displacement seed, the acceptable codes per axis, and the lifting plan. The lifting plan prunes low-bit prefixes as it extends each 16-bit X/Z pair to 28 bits within the search bounds. For jobs that permit offset errors or exceed the lifting bounds, compiled offset checks evaluate candidate positions directly. [Standalone bit lifting reference](./fast_bit_lifting.rs)

`rules::gradient` validates the edition, rule ID, world seed, and materials. It compiles rotated observations into checks that evaluate the bedrock floor and deepslate transition at candidate positions. The shared evaluator calls those checks through the same interface it uses for faces and offsets. [Minecraft Overworld rule data](https://mcasset.cloud/1.21.11/data/minecraft/worldgen/noise_settings/overworld.json)

A new algorithm for an existing observation family can be implemented in that family's directory. Its compiler selects the algorithm and prepares checks. A new observation family also needs an entry in the input document and a dispatch arm in the shared evaluator. Rule-specific acceleration belongs alongside the rule's compiler and checks.

## GUI integration

A GUI can collect and preview observations, generate schema v2 JSON or TOML, and pass it to `Search::parse`. Use `info`, `settings`, and the plan methods to populate the search preview. Call `scan_cpu` or pair `create_gpu` with `scan_gpu` on a background job. Forward match batches and progress callbacks to the UI thread and provide a cancellation callback that reads the UI's stop flag. Offset-only jobs expose unknown height through `SearchInfo::resolves_height`.
