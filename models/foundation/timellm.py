import torch
import torch.nn as nn

class Model(nn.Module):
    """V2-native Time-LLM-style patch reprogramming bridge using a frozen GPT-2."""
    def __init__(self, args):
        super().__init__()
        try:
            from transformers import GPT2Model
        except ImportError as e:
            raise ImportError("Install transformers: pip install transformers") from e
        self.pred_len, self.patch_len = int(args.pred_len), int(args.patch_len)
        self.stride = int(args.stride)
        path = getattr(args, "pretrained_path", None) or "gpt2"
        self.llm = GPT2Model.from_pretrained(path)
        d = self.llm.config.n_embd
        self.reprogram = nn.Linear(self.patch_len, d)
        self.head = nn.Linear(d, self.pred_len)
        if getattr(args, "freeze_backbone", True):
            for p in self.llm.parameters(): p.requires_grad = False

    def forward(self, x):
        if x.ndim == 3: x = x.squeeze(-1)
        if x.ndim != 2: raise ValueError(f"TimeLLM expects [B,T] or [B,T,1], got {tuple(x.shape)}")
        mu = x.mean(1, keepdim=True).detach()
        sd = torch.sqrt(x.var(1, keepdim=True, unbiased=False)+1e-5).detach()
        z = (x-mu)/sd
        if z.shape[1] < self.patch_len: z = torch.nn.functional.pad(z,(0,self.patch_len-z.shape[1]))
        patches = z.unfold(1,self.patch_len,self.stride)
        h = self.llm(inputs_embeds=self.reprogram(patches)).last_hidden_state
        return (self.head(h.mean(1))*sd+mu).unsqueeze(-1)
