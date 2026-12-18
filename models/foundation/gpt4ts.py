import torch
import torch.nn as nn

class Model(nn.Module):
    """Compact GPT-2 patch forecaster in the GPT4TS/OFA design family."""
    def __init__(self, args):
        super().__init__()
        try:
            from transformers import GPT2Model
        except ImportError as e:
            raise ImportError("Install transformers: pip install transformers") from e
        self.pred_len, self.patch_len = int(args.pred_len), int(args.patch_len)
        self.stride, self.seq_len = int(args.stride), int(args.seq_len)
        path = getattr(args, "pretrained_path", None) or "gpt2"
        self.gpt = GPT2Model.from_pretrained(path)
        d = self.gpt.config.n_embd
        self.patch = nn.Conv1d(1, d, self.patch_len, stride=self.stride)
        n = max(1, (self.seq_len-self.patch_len)//self.stride+1)
        self.head = nn.Linear(n*d, self.pred_len)
        if getattr(args, "freeze_backbone", True):
            for p in self.gpt.parameters(): p.requires_grad = False

    def forward(self, x):
        if x.ndim == 3: x = x.squeeze(-1)
        if x.ndim != 2: raise ValueError(f"GPT4TS expects [B,T] or [B,T,1], got {tuple(x.shape)}")
        mu = x.mean(1, keepdim=True).detach()
        sd = torch.sqrt(x.var(1, keepdim=True, unbiased=False)+1e-5).detach()
        z = ((x-mu)/sd).unsqueeze(1)
        if z.shape[-1] < self.patch_len: z = torch.nn.functional.pad(z, (0,self.patch_len-z.shape[-1]))
        tok = self.patch(z).transpose(1,2)
        h = self.gpt(inputs_embeds=tok).last_hidden_state
        return (self.head(h.flatten(1))*sd+mu).unsqueeze(-1)
