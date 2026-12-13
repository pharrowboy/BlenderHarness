# Blender Headless Harness

Turn one reference image into a 3D model. A vision model - reached through OpenAI's Codex and the ChatGPT plan it
is signed in to, or served over an OpenAI-compatible API (llama.cpp, vLLM, LM Studio, Ollama ...) - writes Blender
Python step by step; the harness runs it in headless Blender, measures the result, renders it from several sides
and sends that back - until the model matches the picture. A web UI shows the model growing in real time.
<img width="2558" height="1212" alt="image" src="https://github.com/user-attachments/assets/4748e3b7-414f-4f96-a96f-2ab61b2f3e06" />

```
image ──► prepare ──► spatial blueprint ──► blockout check ──► build loop ──► detail pass ──► final files
          grid,        the model plans       rendered and        code → measure → render      close-ups,      textured GLB,
          mask,        parts in metres,      compared            → feedback, every step,      flush colour    .blend, render,
          palette      materials, steps                          as many as the model needs   areas, details  script
```

## Requirements

- Python 3.11 or newer (tested with 3.11 and 3.12)
- Blender 4.2 or newer (tested with 4.2, 4.4 and 5.1). The newest installed version is found automatically;
  set `HH_BLENDER` or pass `--blender` to choose one.
- A model that accepts images: **Codex**, installed and signed in (`codex login`), or a model server with an
  OpenAI-compatible `/v1/chat/completions` endpoint.

## Quick start

```
pip install -r requirements.txt
python -m harness doctor          # checks Blender and the model
python -m harness serve --open    # web UI on http://127.0.0.1:8765
```

`run.bat` / `run.sh` do the last line.

In the UI: drop an image, pick a style, press **Generate 3D model**. When a job is finished you can keep talking to
it ("make it taller and paint it blue") and the model continues from its result.

## The model

**Codex** is the default. The harness starts the Codex that is installed on this computer (`codex app-server`, the
interface of Codex's own apps) and uses its sign-in, so a job runs on that ChatGPT plan and with the models the
plan offers. The harness changes none of your settings in `~/.codex` and never reads the stored sign-in; the
threads of a job are not saved to Codex's history (Codex keeps its own logs there, as always). The one thing it
removes there is its own: the copy Codex keeps of each picture it painted for a job (see *Generated textures*).

- *Which Codex:* the newest one found - the copy Codex's desktop app keeps up to date under `~/.codex/packages`,
  the `codex` command, the copy of an editor extension. A new model needs a new Codex; `python -m harness doctor`
  lists what was found. `HH_CODEX` names one by hand.
- *Model and reasoning effort:* `gpt-6.3-astra` at effort `persistent` unless **Settings** says otherwise; the
  lists there come from Codex. An empty choice means "as Codex itself is set" (`~/.codex/config.toml`). A job
  that asks for a model or an effort Codex does not offer ends at once and says what is on offer.
- *What Codex is given:* a thread that only answers. The MCP servers, plugins, shell, web search and coding
  instructions of your Codex are switched off for it, and the harness's own instructions take their place: the code
  runs in the harness's Blender, not in Codex. Each reply is one step; "persistent" shows in how long the model
  thinks about a step (minutes, at times) and in how many steps it takes, not in one endless turn.
- *What it costs:* every reply counts against the usage limit of the plan. The log of a job says how much of the
  plan was used before and after it, the chip in the top bar says it too. One Codex thread serves a conversation
  for as long as the harness only adds to it, so earlier steps come out of the prompt cache; when old steps are
  shortened (context budget, 160,000 tokens with Codex) a new thread reads the history once more.
- *When something goes wrong:* a failure on OpenAI's side (overload, a lost connection) is tried again up to three
  times. A plan whose limit is reached is not: the job ends with what it has built, and a message to it continues
  it when the limit has reset.

An **OpenAI-compatible server** is the other choice: *Settings - Answers come from*, `HH_PROVIDER=openai`, or
`--provider openai` / `--base-url URL` on the command line. The server defaults to `http://192.168.1.211:8000/v1`;
change it in **Settings**, or with `HH_BASE_URL`. With no model chosen the first model the server lists is used
(a vision model is preferred).

With a server, a job does not fail just because it is not ready: while nothing answers at the address (server not
started yet, restarting) it keeps trying for about 90 seconds, and while the server answers "503 unavailable"
(llama.cpp does that while it loads the model) for up to 10 minutes. A reply that breaks off half-way - the server
died while writing - is thrown away and asked for again, at most twice. The status line and the log say that the job
is waiting, and **Stop** works at any time. A server that accepted a request and then stays silent for the whole
request timeout is not asked again. If the wait runs out, a job that has built something ends with what it has, and
you can continue it later with a message. The chip in the top bar checks the server again by itself, so it turns
green when you start the server.

## Styles

| Style | What the model aims for | Triangle budget |
|---|---|---|
| `realistic` | true proportions, real-world scale, physically based materials | 300,000 |
| `cartoon` | exaggerated, rounded, toy-like forms with bold flat colours | 150,000 |
| `lowpoly` | faceted, minimal geometry with flat shading and a tight palette | 5,000 |
| `stylized` | clean, appealing game-art forms: chunky, tapered, softly bevelled | 100,000 |

A style changes the instructions, the default tessellation, the material defaults and the rules the result is
checked against.

## The spatial enhancer

A language model is weak at 3D positions, so the harness measures for it and says what it found:

- **Measurement grid** - the reference is shown a second time with a 0-100 grid, so positions can be read off.
- **Colour palette** - the colours of the reference are measured (lit tones, share, where on the subject) and given
  with the planning request, so parts get the picture's colours rather than the usual ones.
- **Spatial blueprint** - before modeling, the model writes a plan in metres: camera angle, bounding box, size and
  every part with shape, size and centre. A tilted bar - an arm, a leg, a strut - can be given by its two end
  points and a radius instead, which spares the model the rotation angles. The harness builds the plan as a
  blockout, renders it next to the reference and lets the model correct it. While the blockout's outline still
  differs from the reference and the last correction brought it closer, the model gets a further correction (two
  at most, each one more reply of the model); one that makes the plan fit worse is thrown away again.
- **Annotated views after every step** - one sheet with the reference, the same camera as the reference, the
  opposite side and front / side / top orthographic views with metre rulers, a ground grid and numbered parts.
- **Silhouette comparison** - the outline of the reference is drawn over the matched view, and the two outlines are
  compared in 40 slices from the top of the subject to its bottom. A stretch where the model is clearly wider or
  narrower is named with its height, the world heights that belong to it and the parts found there ("62-75% from
  the top (about z 0.31 to 0.47): your model is WIDER than the reference there (0.37 vs 0.30 of the height). Parts
  at that height: torso, pants"). Most such stretches are not a part of the wrong width, though, but the end of a
  wide part in the wrong place, and a model that is given two widths scales by them. So the harness tells the two
  apart - is the model's outline there the reference's outline of a little further up or down? - and says an end
  as an end, with the distance: "30-48% from the top: your model is NARROWER than the reference there - what is
  wide just above it has to reach about 10% of the height, 0.12 m, further DOWN. A wide part just above it: cap".
  A part that sits too high or too low as a whole is said as that. Widths leave out what one slice up or down
  explains, because the two outlines are not aligned better than that. A cast shadow in the reference is
  recognised and left out, and where the reference cannot prove its own outline - a white part in front of a
  white wall - the model is not blamed for the difference.
- **Sizes and positions first** - the harness keeps the best overlap there has been, with where every part was
  then. A step that makes the outline fit worse is told so at once, with what it changed and where that was before
  ("It changed 'cap' (height 0.58 -> 0.52, centre z 0.92 -> 0.95)"), and a model that has slid well below its best
  is reminded a few times. While the outline is off, the hints and the detail pass put it before any detail.
- **Spatial report** - a table of all parts (size, position, triangles) and what is wrong: parts that float, are
  hidden inside others, duplicates, parts missing from the plan, a model that does not stand on the ground, left/right
  asymmetry, a colour marking built as a bulging solid, the triangle budget.
- **Ends of limbs** - a part that continues a limb has to begin where the limb ends. A hand that is centred on the
  end point of its arm touches it, floats nowhere and is hidden nowhere - and still looks wrong: it lies over the
  arm's end like a lid, and the arm's round end sticks out of it. The harness measures this at the free end of every
  limb (how far the part reaches back along it, how much of the rounded end still shows) and reports it as
  `ATTACHMENT`, with the line that fixes it: `hh.stick('hand_R', 'arm_R', 'tip')`. A ball of a hand or a shoe that
  hides the end, a paw that is no wider than the leg, and an arm that merely rests on a thigh are left alone.
- **Colour check** - large parts whose colour clearly differs from the reference at the same place are named. It
  stays silent when the two pictures do not line up there.
- **Progress tracker** - a hint that no edit changes is marked and then dropped, and parts that are moved back and
  forth are called out, so a small model does not burn its steps in a loop. A hint only counts as "tried without
  effect" in steps that moved or resized a part at that height - a step that painted the eyes says nothing about
  the legs. A part that is merely reworked several steps in a row gets a question instead ("if the views do not
  show it getting better, leave it").

## Modeling tools

The model writes ordinary Blender Python and gets a helper module `hh` that works in metres and world coordinates
(`+X` right, `+Y` back, `+Z` up, ground at `z = 0`, front facing `-Y`). The full reference the model sees is
`harness/blender/worker/hh_api.md`. In short:

- **Shapes** - `box`, `sphere`, `cylinder`, `cone`, `capsule`, `torus`, `limb`, `beam`, `pipe`, `lathe`, `extrude`, `mesh`
- **Placing** - `place`, `place_on`, `stick`, `surface_point`, `align`, `move`, `rotate`, `scale`, `resize`, `mirror`,
  `radial`, `ground`, `center`, `fit`. `stick(part, limb, 'tip')` puts a part on the free end of a limb, centred on
  its axis, so that it begins where the limb ends. `join` gives a piece that has no colour yet the colour of the
  piece it is joined to.
- **Shaping** - `bevel`, `subsurf`, `shade`, `taper`, `bend`, `twist`, `deform`, `boolean`, `solidify`, `decimate`,
  `densify`, `noise`
- **Organic detail** - `fuse` melts overlapping parts into one seamless mesh; `sculpt` applies a brush (draw, inflate,
  grab, smooth, flatten, pinch, crease, twist) to a place on the surface, optionally mirrored; `fingers` grows
  fingers out of a hand (toes or claws out of a foot), pointing onwards from the arm it hangs on. The blueprint's
  list of details asks for them wherever the reference shows an open hand.
- **Colour** - `material`, `paint`, `gradient`, `paint_faces`, and for markings:
  `patch` paints a colour area **flush on the surface** (belly, muzzle, paw pads, spots, stripes) by cutting its
  outline into the mesh - an oval, or `shape='rect'` for panels, screens and labels - and `inlay` turns a part that
  was built as a solid on top of another into such an area.
- **Finishes** - `finish='fur'` on any shape or `hh.finish(obj, 'fur')` says what a part is *made of*: plastic, clay,
  metal, wood, fabric, fur, leather, stone, rubber, ceramic, skin or glass (see *Output quality*). The report lists
  every colour of a part with its own finish, and `hh.finishes(obj)` returns the same.
- **Textures** - the name of a generated texture works wherever a colour does (`color='frog_skin'`, `paint`, `patch`),
  and `hh.texture(obj, 'frog_skin', size=, relief=, tint=)` sets how it lies (see *Generated textures*).

A step whose code fails changes nothing: the scene is put back as it was after the step before, and the model gets
the error with its line. That also holds for a step that runs to its end but leaves coordinates that are not numbers
in a mesh - NaN or infinity, from the root of a negative number or a division by zero in the model's own numpy
code. A part like that has no shape: it cannot be measured, and rendering it can take Blender down. The model is
told which part it is, the line numpy warned about and what to write instead.

### Finer detail

After the main build a **detail pass** shows the model magnified close-ups of the same regions of the reference and
of its model, together with a checklist: colour markings must be flush, seams fused, small details added. When the
outline still differs from the reference at that point, the list begins with those sizes and positions - before
anything is fused, because fused parts can no longer be moved one by one. The pass has its own steps
(`Detail-pass steps`, default 5). Painting an area again in a later step replaces the older area of that colour;
painting it in the object's own colour removes it.

A model that wants to finish the detail pass while round parts of one colour still enter each other as separate
solids - the head, body and limbs of a creature built from balls and capsules - is asked once, with the `hh.fuse`
call for each such group, to melt those that are one skin in the reference. Boxes, slabs and discs never count
(hard things are made of separate pieces), nor do parts in different colours or what is fused already, and the
model may answer `DONE` when the parts are things of their own.

## Generated textures

Plain colours cannot give a pattern: spotted skin, striped fur, wood grain, checked cloth, brick, rust. For those the
model can have a picture painted by **Codex's image skill** (`imagegen`, the image generation that is built into
Codex) and wear it on the model.

- *How the model asks:* with a line of its own above the code of a step -
  `TEXTURE frog_skin: bumpy green frog skin with small darker warts, olive and moss green` (a model that writes
  the line inside the code block is understood as well). The harness has the
  picture made **before** that step runs, so the same step can already use it: the name works wherever a colour
  does (`hh.sphere('body', 0.2, color='frog_skin')`, `hh.paint`, `hh.patch` for an area of it), and
  `hh.texture(obj, 'frog_skin', size=0.1, relief=0.3, tint='#6B8A24')` sets how large one repeat of the pattern is
  in metres, how deep its dark parts lie, and shifts its colours. The next message to the model shows the picture
  repeated 2 x 2, its working views show it on the model, and the report names it with its average colour.
- *What becomes of the picture:* the generator is asked for a square, evenly lit surface seen straight on, in the
  look of the job's style. Many generated pictures repeat as they come - flat cartoon prints nearly always - and
  are kept untouched. In the others, what keeps them from repeating is mended. A slope of light - one side
  brighter than the other, all over the picture - is taken out. A regular pattern - checks, stripes, a weave,
  bricks - is cut after a whole number of its repeats, so that it ends where it can begin again (blending its two
  sides would tear it). Any other surface whose edges show has its two sides overlapped along the line where they
  differ least. What is cut away makes the picture a little smaller, and one repeat need not be square
  afterwards: it is laid on in its own proportions, so a check stays a square. It is laid on the model by its
  position in space, from three sides, which give way to each other where the surface turns: an organic surface
  in a wide soft strip, a regular pattern in a narrow one so that it stays crisp, and a print - flat shapes with
  hard edges, a cartoon's spots - in a line, where a spot is cut instead of showing twice and pale. There is
  nothing to unwrap, the picture does not stretch, and parts that are fused or sculpted later keep it.
- *Where it falls short:* where the three sides meet on a round form, a pattern does not run on unbroken - checks
  or a weave show a join there. And a pattern whose lines get thinner than about 1/200 of the model can no longer
  be seen in the pictures; it shimmers instead (a larger `size=` cures it).
- *Where it shows:* in the working views and the live viewer (a 512 px copy), in the final render, in the saved
  `.blend` (packed into the file) and baked into the texture maps - colour into the base colour map, relief into
  the normal map. `FBX` carries the images inside the file; `OBJ` and `USD` exports come as a zip with them.
- *What it costs:* one picture takes about half a minute and is one image generation on the ChatGPT plan Codex is
  signed in with (a small Codex turn of about 20,000 input tokens, and the plan's allowance for images). Asking for
  the same name with the same description again costs nothing; another description makes the texture anew and
  replaces it wherever it is used. A run can have **8** textures unless you set another number (0 to 24); a
  follow-up message to a job is a new run. A texture that cannot be made does not cost the step: what was to wear
  it is plain grey, and the model is told why. After three failures in a row, or when the plan has no more image
  generations, the run goes on in plain colours.
- *With a model server:* the pictures still come from Codex. It is started for them alone - the answers keep
  coming from your server - and when Codex is not installed, not signed in, or its account has no image
  generation, the log says so and the job works with plain colours. `python -m harness doctor` says in one line
  whether generated textures are available, and if not, why.
- *What the generator is given:* the one line the model wrote, and the fixed request around it. Not the reference
  image, not the conversation.
- *Switching it off:* **Settings - Output quality - Generated textures**, per job under *Options*, or
  `--no-image-textures`; `--max-textures N` sets the number.

The pictures of a job are kept in its folder (`textures/`, at most 2048 px, JPEG). Codex's image tool also saves
every picture it makes under `~/.codex/generated_images/<thread>/`, about 3.5 MB each; the harness takes its own
picture out of there as soon as it has it, and the folder of that thread when it is empty. Nothing else in that
folder is touched.

Not part of it: a single picture placed once (a logo, a face, a label) - a texture always repeats over the surface
it is on; markings of that kind are still painted with `hh.patch`.

## Steps

The model decides how long a job takes. Its blueprint names the number of build steps it plans (`"steps": 12`); in
every reply it can add the line `MORE STEPS: n` to extend that plan, and when the planned steps are used up it is
asked whether the model is finished - `DONE` ends the build, anything else carries on. A reply that simply contains
more code also carries on.

There is **no step limit** unless you set one: a job ends when the model says `DONE`, when you press **Stop**, or
when the drive of the data folder runs out of room (see *Files of a job*). A limit can be set in **Settings**, per
job under *Options*, or with `--step-limit N` (main build and detail pass together; part of it is kept for the
detail pass); an empty field or `0` means none. Untick *Model chooses and extends its steps* (or `--fixed-steps`)
for the old behaviour: exactly *Steps planned* steps.

## Output quality

Three independent things, set in the settings dialog or per job under *Options*:

**Mesh detail** multiplies the resolution of the geometry. Round forms get that many times the segments, `hh.fuse`
that many times the voxels across the model, bevels and curves more steps:

| Mesh detail | cartoon sphere | fused body (a teddy bear) | Blender time per step | preview file per step |
|---|---|---|---|---|
| Standard | 48 segments | 72,000 triangles | 1.8 s | 1.3 MB |
| High (2x) | 96 | 285,000 | 2.2 s | 6.6 MB |
| Ultra (3x) | 144 | 640,000 | 4.7 s | 15 MB |
| Extreme (4x) | 192 | 1,130,000 | 8.6 s | 26 MB |

(measured with Blender 5.1 on a desktop with an RTX-class GPU.) The triangle count grows with the square of the
setting, and so do the files: a job at Extreme easily fills several hundred megabytes, and the browser needs a
moment for each preview. The low-poly style ignores it: its few faces are the look.

A literal "8K mesh" - 8192 samples across the model - would be several hundred million triangles, which no
real-time viewer or game engine can show. Detail finer than Extreme belongs in the normal map, and that is where
the harness puts it:

**Finishes** are the fine surface of what a part is made of - fibres on fur, the weave of fabric, wood grain along
the length of a plank, brush marks on metal, pores on skin. The model only names the material (in the blueprint:
`"material": "fur"`; in code: `finish='fur'`); the harness draws it procedurally, scaled to the model and aligned with
each part. Finishes appear in the final render, in the saved `.blend` (as shader nodes) and in the texture maps - not
in the working views, which stay plain and fast. A part whose material the model never named gets the one its
blueprint planned for that colour; a colour area painted on a surface (a belly, a paw pad, a panel) is the same stuff
as that surface; what is still open gets the style's own surface. Cartoon and stylized draw finishes more softly than
realistic; low poly draws none.

**Textures** bakes all of that into three maps laid over one UV atlas - base colour, normal, and
occlusion/roughness/metallic - at 1K, 2K (default), 4K or 8K (8192 x 8192), and exports the model with them. The
normal map is left out when nothing on the model has relief that shows (a toy of smooth plastic, say): the model is
then smaller and looks the same.

| File | What |
|---|---|
| `final/model.glb` | the model with maps of at most 2K: what the viewer shows and what most uses want. The maps are 4K when 2K would show less than 300 texels per metre of surface (a very large model, or one of very many pieces) |
| `final/model_8k.glb` | the same model with the full maps (4K and 8K only; 10-60 MB at 8K, growing with the mesh detail) |
| `final/textures_8k.zip` | the maps on their own, as JPEG |

Baking runs in Cycles on the GPU when there is one (OptiX, CUDA, HIP, Metal, oneAPI) and takes about 5 seconds at
2K and about 40 seconds at 8K on an RTX-class card, whatever the mesh detail; on the CPU it takes longer, and a
pass the graphics card cannot do is repeated there. Blender needs a lot of memory for a moment while it bakes a
large map: about 14 GB of RAM and 3 GB of graphics memory at 8K, about 4 GB of RAM at 4K (measured). A bake that
fails is repeated one size smaller, and the result says so; when none succeeds, the job still ends with the plain
model. *Textures: none* skips the bake and exports plain materials.

A texture has room for only so many pieces. Every *island* of the layout - a patch of surface that is unwrapped in
one piece - needs a gap around it, so that its colours do not run into its neighbours', and the gaps of very many
islands add up to more than the texture is wide. A model with fur in tufts, hair in strands, chain mail in rings or
hundreds of rivets is cut into that many: one orc was 147,000 islands, the islands were given no size at all, and
every map came out black. So the bake counts the islands first. When there are more than fit, every small piece of
one plain colour is laid out flat as two islands - its front and its back - instead of one per side, at half the
texels per metre of the rest of the model, and the gap gets narrower, down to two texels. A small piece that shows
something - an eye with its iris and pupil, a badge, a part that wears a generated texture - is left as it was
unwrapped and gets up to twice the texels per metre instead (as long as that takes no more than a tenth of the
texture). A piece with much of its surface on edge to its flat side is left as it was unwrapped too, at the usual
detail: the walls of a brick would get no texels at all. The layout is then checked (it has to lie on the texture and fill at least 5% of it; otherwise it is
packed again with half the gap), and so are the maps after the bake: a bake that wrote nothing counts as failed,
instead of handing out black maps. The log says when pieces share the maps at half the detail and how many texels
per metre the maps show - the orc gets about 580 at 8K, where a model of a few parts gets several thousand: such a
model looks like its render as a whole and is softer than it in a close view of the face. Counting, flattening and
packing take time on such a model: its bake takes about three minutes, nearly half of that for the layout.

Two more things are looked after in every layout. An island is unwrapped as it is seen from one side; where the
surface hangs over itself there - a brow over an eye socket, the rim of a nostril, a fold of cloth - two parts of
the island would lie on the same texels, and one of them would show the colours of the other. Each such part is
cut out and becomes an island of its own. (A surface that winds over itself in one piece, like a spiral ramp of
two turns, has no part that could be cut out, and stays as it is.) And an island that is narrower than a texel -
the unwrapping leaves slivers a face or two wide, thousands of them on a sculpted head - is moved by less than a
texel onto the centre of one. Left between the centres it would get no texel of its own and show as a black speck
on the model.

## Settings

Set in the web UI (stored in `data/settings.json`) or per job. The important ones:

| Setting | Default | Meaning |
|---|---|---|
| Answers come from | Codex | Codex, or an OpenAI-compatible server (`HH_PROVIDER`) - see *The model* |
| Codex: Model, Reasoning effort | `gpt-6.3-astra`, `persistent` | chosen from what Codex offers; empty = as Codex is set |
| Server: Base URL / API key / Model | see above | the model server. `HH_BASE_URL`, `HH_API_KEY`, `HH_MODEL` override the file while the process runs and are never written to it |
| Server: Reasoning effort, Temperature, Max tokens, Extra request fields | server defaults, 0.6 | passed to the model server |
| Steps planned, Step limit, Model chooses its steps | 14, none, on | see *Steps* |
| Mesh detail, Textures | Standard, 2K | see *Output quality* |
| Generated textures, Most textures per run | on, 8 | pictures from Codex's image skill - see *Generated textures* |
| Blueprint + Blockout corrections | on, 1 | plan first, and how often the plan may be corrected |
| Detail pass + Detail-pass steps | on, 5 | the finishing pass described above |
| Annotations, silhouette, outline, colours | on | the parts of the spatial feedback |
| Context budget | 160,000 tokens with Codex, 32,000 with a server | older steps are summarised beyond this |
| Render engine, tile size, final render size | auto, 448, 1024 | feedback and final images; the final render goes up to 4096 px |
| Blender installation | newest | which Blender to run |

## Command line

```
python -m harness serve [--host 127.0.0.1] [--port 8765] [--open] [--data DIR] [--blender PATH]
python -m harness run IMAGE [--style cartoon] [--notes "..."] [--out DIR]
                            [--provider codex|openai] [--model NAME] [--reasoning-effort EFFORT] [--base-url URL]
                            [--max-steps N] [--step-limit N] [--fixed-steps] [--mesh-detail 1..4]
                            [--textures off|1k|2k|4k|8k] [--no-image-textures] [--max-textures N]
                            [--no-blueprint] [--no-detail-pass]
                            [--detail-steps N] [--no-colour-check] [--no-final-check] [-v]
python -m harness doctor [--provider codex|openai] [--model NAME] [--base-url URL]
```

`run` does one job in the terminal and copies the final files (`model.glb`, `model.blend`, `render.png`,
`build_script.py`, and with 4K or 8K textures the full-size model and the maps) to `--out`. `--model` and
`--reasoning-effort` name a model and an effort of the provider in use; `--base-url` implies `--provider openai`.
`doctor` lists the Codex installations and the models with their efforts, and asks the model one question about a
test picture (with Codex at a low effort, so it costs next to nothing). `pip install -e .` adds the same commands
as `headless-harness`.

## HTTP API

| | |
|---|---|
| `GET /api/state` | settings, styles, Blender installations, the running job |
| `PUT /api/settings` | change settings |
| `GET` / `POST /api/models` | list the models of the configured / a given server |
| `POST /api/jobs` | new job: multipart `image`, `style`, `notes`, `options` (JSON with per-job settings) |
| `GET /api/jobs`, `GET /api/jobs/{id}`, `DELETE /api/jobs/{id}` | list, read, delete |
| `POST /api/jobs/{id}/stop`, `/message`, `/export` | stop, follow-up request, export as `fbx` `obj` `stl` `ply` `usd` (the answer names the file: a zip for `obj`, and for `usd` when the model wears generated textures) |
| `GET /api/jobs/{id}/events`, `/files/{path}` | the event stream so far, any file of the job |
| `WS /ws` | live events |

Every request that changes something must carry an `X-HH-Client` header (any value), for example:

```
curl -X POST http://127.0.0.1:8765/api/jobs -H "X-HH-Client: cli" -F "image=@bear.png" -F "style=cartoon"
```

One job runs at a time; further jobs wait in a queue.

## Files of a job

```
data/jobs/<id>/
    reference.png, events.jsonl, state.json, messages.json
    blockout/NN/     renders of the blueprint blockout
    steps/NNN/       code.py, scene.glb, sheet.jpg, report.txt, checkpoint.blend
    textures/        generated textures: <name>.jpg, <name>.view.jpg (for the browser), <name>.json (what was asked,
                     and how its edges were mended)
    final/           model.glb, model.blend, render.png, build_script.py, model_8k.glb, textures_8k.zip
```

`build_script.py` rebuilds the model when run in Blender (`blender --python build_script.py`); it loads the `hh`
helpers from this checkout, and the generated textures from the folder of the job.

A job with the finest mesh and 8K textures takes up to about 1 GB (a checkpoint per step, the baked maps). A job
that starts with less than 3 GB free on the drive of the data folder says so in its log, and with less than 0.3 GB
it does not start. If the drive fills up while a job runs, the job ends with "The disk is full" instead of a
traceback; the model built so far is kept, and a message to the job ("finish it as it is") continues it once
there is space again. Deleting a job in the web UI removes its folder.

A job without a step limit grows for as long as the model keeps working, so it watches the drive itself: below
3 GB free it removes the checkpoints of earlier steps (only the last one is ever read again - to continue the job
or to export it), and below 1 GB it takes no further step and exports the model as it is.

## Security notes

- The harness **executes code written by a language model** that has just looked at an image you gave it. A static
  code guard keeps that code to modeling (no files, processes, network or session operators), but it is a guard
  rail, **not a sandbox**. Use images and models you trust; `--allow-unsafe` switches the guard off.
- The server binds to `127.0.0.1`. With `--host 0.0.0.0` it prints a link with an access token; anyone who has that
  link can make this machine run model-written Blender code.
- Requests from other web sites are refused (host and origin checks, the `X-HH-Client` header).
- An API key entered in the UI is stored **in plain text** in `data/settings.json` and is only ever sent to the
  server it was entered for. Prefer `HH_API_KEY`, which is not written to disk. `data/` is in `.gitignore`.
- With Codex, the reference image, the renders and the prompts of a job go to OpenAI under the account Codex is
  signed in with. The harness does not read Codex's stored sign-in and passes on neither the name nor the address
  of the account: the web UI and the logs show the plan and how much of it is used, nothing else. Codex is told to
  approve nothing and gets an empty folder as its workspace.
- A generated texture sends one line of text to OpenAI's image generation, under the same account: the description
  the model wrote. With a model server this is the only thing of a job that leaves your network; switch generated
  textures off if nothing may.

## Tests

```
pip install pytest
pytest                      # everything; the Blender tests take about a minute
pytest -m "not blender"     # the fast unit tests only
```

Against another Blender version, set `HH_BLENDER` first:

```
$env:HH_BLENDER = "C:\Program Files\Blender Foundation\Blender 4.2\blender.exe"; pytest      # PowerShell
HH_BLENDER="/path/to/blender" pytest                                                           # bash
```

The Blender tests include `tests/blender_scripts/api_checks.py`, which calls every function of the documented `hh`
API once, and the test fails when a documented function has no check.

`tests/mock_llm.py` is a scripted stand-in for a model server (`python tests/mock_llm.py --port 8099`), used by the
end-to-end tests and handy for trying the UI without a model:
`HH_PROVIDER=openai HH_BASE_URL=http://127.0.0.1:8099/v1 python -m harness serve`.
`tests/fake_codex.py` is the same for Codex: it speaks the part of Codex's protocol the harness uses and plays the
same scripted session (`HH_CODEX=tests/fake_codex.py python -m harness serve`), and "paints" a plain picture in
the first colour a description names. The tests always run against it and never start the Codex of the machine or
look into its folder, so they use nobody's plan.

## Layout

```
harness/            agent loop, prompts, spatial analysis, vision (masks, silhouettes, colours), server, jobs,
                    the two model clients (codex.py: Codex and its image skill, llm.py: OpenAI-compatible servers),
                    textures.py (a generated picture becomes a seamless texture)
harness/blender/    Blender discovery and the session that talks to the worker
harness/blender/worker/   runs inside Blender: the hh helpers, sculpting, measuring, rendering, export
web/                the UI (plain ES modules, three.js is vendored - no build step, works offline)
tests/              unit tests, Blender tests, end-to-end tests with the scripted model
```

## Limits

- The result is only as good as the model. Small local vision models get the overall form and colours right more
  often than fine anatomy; the feedback loop corrects a lot, not everything.
- With Codex at a high reasoning effort a step can take minutes, and a job without a step limit can use a large
  part of the plan's allowance. **Stop** ends a job at any time and exports what is built.
- Meshes are built from primitives, fused and sculpted - there is no photogrammetry or neural reconstruction, and
  no texture is projected from the image. Colour comes from materials, flush colour areas and generated textures -
  pictures painted from the model's description of a surface, which repeat over it; the texture maps hold those
  plus procedural material detail, not the pixels of the photo.
- The other export formats (`fbx`, `obj`, `stl`, `ply`, `usd`) carry the plain materials and the images of generated
  textures (`stl` and `ply` have no materials at all), not the baked maps and not the procedural finishes.
- One image means one view: the back of the subject is the model's guess.
- The outline comparison needs a subject that can be told from its background: a cut-out with transparency is exact,
  a plain backdrop works, a busy one switches the comparison off. Parts that are almost the colour of the backdrop
  are not measured (and not held against the model).
