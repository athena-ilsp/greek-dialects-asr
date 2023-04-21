import os
from pathlib import Path

from asr_text_normalizer.normalizer import cfg, normalize_txt, parse_args

args = parse_args()
config = cfg.NormalizeConfig.from_args(args)

if os.path.isfile(args.txt_path):
    normalize_txt(
        txt_path=args.txt_path,
        encoding=args.encoding,
        config=config,
        nj=args.nj,
        out_file=args.out_file,
    )
elif os.path.isdir(args.txt_path):
    if args.out_file:
        os.makedirs(args.out_file, exist_ok=True)
    for fname in Path(args.txt_path).rglob("*.txt"):
        if not args.out_file:
            # in place normalization
            out_file = fname
        else:
            out_file = os.path.join(args.out_file, os.path.basename(fname))
        normalize_txt(
            txt_path=fname,
            encoding=args.encoding,
            config=config,
            nj=args.nj,
            out_file=out_file,
        )
