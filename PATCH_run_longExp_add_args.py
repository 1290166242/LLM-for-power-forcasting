# Add inside build_parser(), immediately after --model_kwargs:
parser.add_argument("--pretrained_path", type=str, default=None)
parser.add_argument("--foundation_cache_dir", type=str, default=None)
parser.add_argument("--foundation_context_len", type=int, default=512)
parser.add_argument("--foundation_quantile", type=str, default="0.5")
parser.add_argument("--foundation_freq", type=str, default="h")
parser.add_argument("--local_files_only", type=str2bool, default=False)
parser.add_argument("--freeze_backbone", type=str2bool, default=True)
parser.add_argument("--moirai_num_samples", type=int, default=100)
