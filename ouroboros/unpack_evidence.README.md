# Evidence packs

Each `<task>[.<gen>].xz` is one xz stream (LZMA2 preset 1) of a settled task's evidence: its
`source_handles/context_checkpoints/*` files first, then every blob its call manifests
reference, raw bytes back to back. `<task>[.<gen>].members.json` is the authority: header
(task, generation, format_version, codec, preset, dict_size, raw_total, packed_total,
pack_sha256, created_at) and members (sha256, kind, size, offset, path for handles).
`index.sqlite` is a cache of where each sha256 lies: Ouroboros's packing pass alone rebuilds it
from the sidecars when it is missing or damaged; a task's own evidence is read without it.

Ouroboros reads packed members in place. To get loose files back without the app:

    python3 unpack_evidence.py <task_id> | --all | --usage-archive

Blobs return as `observability/blobs/<sha256>.<kind>.gz` (gzip), handles under
`task_results/artifacts/<task>/source_handles/context_checkpoints/`, both sha256-verified.
