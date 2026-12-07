# PyTorch (CPU) as the reference for `abla-grad train` (tools/train_ref.py): nix-shell tools/train-oracle.nix --run '...'
{ pkgs ? import <nixpkgs> { } }:
pkgs.mkShell {
  packages = [ (pkgs.python3.withPackages (ps: [ ps.torch ps.numpy ps.safetensors ps.tokenizers ])) ];
}
