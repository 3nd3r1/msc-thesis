# Machines

Where runs go and what each machine can take.

## Local PC

Only code and tiny synthetic checks.
Loading a full dataset pool, embeddings or a kNN crashed it on 2026-11-23.

## Dragon

The default run machine, reached over Tailscale SSH, which sometimes needs a browser login.
Runs go in `~/msc-thesis-run`.
Intel i5-11600K, 6 cores and 12 threads, 15 GB RAM, about 1 TB free disk.
Less RAM than the 16V Verda Turin, which has 64 GB.

## Verda

Finnish cloud, mostly GPUs, a few CPU types.
The CLI is in `shell.nix` as `.bin/verda-1.10.0/verda`.
`verda status` shows the balance and running VMs, `verda availability` and `verda availability --spot` what is free, `verda instance-types --cpu` the catalog.
The availability list lags, a type it lists can already be gone at create time.
On 2026-11-30 the spot list showed `CPU-TURIN.180V.720G` for minutes while every create got `503 Not enough resources`.

Setup that works:

- Image `24.04.base`, SSH as root with `~/.ssh/id_3nd3r1`, the account's SSH key is `laptop`.
- The `.CC` confidential computing types refuse SSH as root, do not use them.
- Turin types need `--kind gpu` in `vm create`, `--kind cpu` only accepts types starting with `CPU.`.
- Spot needs `--is-spot --contract spot`, and `--os-volume-on-spot-discontinue keep_detached` keeps the disk if the VM is taken back.
- Python 3.14 from uv with the versions of the local nix shell, plus `torch_geometric` if Cora is loaded.
- Copy the repo with `git archive HEAD` and only the data the script reads, check checksums both ways.
- Delete the VM with its volume when the results are back, a running VM bills even when idle.
- `vm delete` needs `--agent --yes`, otherwise it waits on a prompt, and `--with-volumes` can still leave the disk, so check `verda volume list` and delete it there.
- `pkill -f name` over SSH kills its own shell when the command line contains the name, use `pgrep` then `kill`.

CPU types used or considered, catalog prices in dollars per hour on 2026-11-30:

| Type | vCPU | RAM | On demand | Spot |
| --- | --- | --- | --- | --- |
| `CPU-TURIN.16V.64G` | 16 | 64 GB | 0.19 | 0.08 |
| `CPU-TURIN.180V.720G` | 180 | 720 GB | 2.16 | 0.86 |
| `CPU-TURIN.360V.1440G` | 360 | 1.4 TB | 4.32 | |

A 180V Turin ran 07 in 2.5 hours and 08 in 2 hours 40 minutes.
The 8 GPU types have 160 to 176 vCPUs but cost 8 to 42 dollars an hour, not worth it for CPU work.
