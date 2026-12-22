# ASD surrogates — moved

> **These nine modules left this repository on 2026-12-21.** They are
> `asteer.app.surrogates` now, in `autoagent_steered_diffusion`, the application that
> commissioned them.

Three surrogates trained from *measured physics* — MD and alchemical free-energy labels that
cost GPU-hours each — and served back as resident streams into the campaign that produced the
designs. **Model A** `lig_anchor`, **Model B** `pocket_preorg`, **Model C** `aff_delta`, each a
driver plus a ROME training wrapper, over one corpus hook and one stream layer.

## Why they are not here any more

They were never an example of ROME. They were an application's models *hosted on* ROME's
trainer and stream manager — roughly 6,800 lines, with 5,400 lines of their own tests, against
a corpus and a promotion gate that live in another repository entirely. A reader who came to
`examples/` to learn how to write a `TrainTask` had to read past all of it.

What that cost was not only readability. The modules were importable **two ways at once** — as
`examples.impress.small_molecule_binding.*` from this checkout's root, and bare from the
example directory — because a Dragon worker is a fresh interpreter that had to import them by
name to unpickle a stream task, and the only channel that reached it was `$PYTHONPATH`. Three
jobs died on that and only the third said so. One installed package has one name.

## What this repository kept

Everything of ROME's that they used, which is the public surface and no more: `Manager`,
`TrainerConfig`, `StreamConfig`, `StreamKind` and `TrainTask` — all already exported from
`rome` and `rome.train`. **No ROME symbol had to be made public for the move**, which is the
clearest evidence that the seam was in the right place and only the code was on the wrong side
of it.

`examples/impress_r/` is untouched, including its own `small_molecule_binding`, which is a
different example by different authors.
