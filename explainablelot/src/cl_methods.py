"""Modular Continual Learning regularization, distillation, and memory accounting."""
import copy
import numpy as np
import torch
import torch.nn.functional as F


class EWCState:
    """Online/Cumulative Elastic Weight Consolidation (Kirkpatrick et al. 2017).

    Estimates empirical diagonal Fisher Information on the completed task's training
    data (strictly within seen classes) and penalizes drift from consolidated weights:
        L_ewc = (ewc_lambda / 2) * sum_i F_i * (theta_i - theta*_i)^2
    """
    def __init__(self, gamma=1.0):
        self.gamma = float(gamma)
        self.params = {}
        self.fisher = {}

    @property
    def active(self):
        return len(self.params) > 0

    def consolidate(self, model, x, y, task_indices, seen_classes, device, batch_size=256):
        model.eval()
        classes = list(seen_classes)
        is_prefix = classes == list(range(len(classes)))
        class_to_local = {c: i for i, c in enumerate(classes)}

        new_fisher = {n: torch.zeros_like(p, device=device) for n, p in model.named_parameters() if p.requires_grad}
        total = 0
        for start in range(0, len(task_indices), batch_size):
            batch_ids = task_indices[start:start + batch_size]
            inputs = torch.as_tensor(x[batch_ids], device=device)
            raw_targets = torch.as_tensor(y[batch_ids], dtype=torch.long, device=device)
            model.zero_grad(set_to_none=True)
            logits = model(inputs)
            if is_prefix:
                sel_logits, targets = logits[:, :len(classes)], raw_targets
            else:
                sel_logits = logits[:, classes]
                targets = torch.tensor([class_to_local[int(v)] for v in raw_targets.tolist()],
                                       dtype=torch.long, device=device)
            loss = F.cross_entropy(sel_logits, targets, reduction="sum")
            loss.backward()
            for name, param in model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    new_fisher[name] += (param.grad.detach() ** 2) / max(1, len(batch_ids))
            total += 1
        model.zero_grad(set_to_none=True)

        denom = max(1, total)
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            f_t = new_fisher[name] / denom
            if name in self.fisher:
                self.fisher[name] = self.gamma * self.fisher[name] + f_t
            else:
                self.fisher[name] = f_t
            self.params[name] = param.detach().clone()

    def penalty(self, model):
        if not self.active:
            return torch.tensor(0.0, device=next(model.parameters()).device)
        total = torch.tensor(0.0, device=next(model.parameters()).device)
        for name, param in model.named_parameters():
            if name in self.params:
                total = total + torch.sum(self.fisher[name] * (param - self.params[name]) ** 2)
        return 0.5 * total

    def memory_bytes(self):
        # Stores both parameter snapshot (float32) and Fisher diagonal (float32)
        return int(sum(p.numel() * 4 for p in self.params.values()) * 2)


def freeze_teacher(model):
    """Create a strictly frozen teacher snapshot for LwF or ER+KD."""
    teacher = copy.deepcopy(model)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


def kd_loss(student_logits, teacher_logits, old_classes, temperature=2.0):
    """Knowledge Distillation KL loss on old classes only (Li & Hoiem 2017)."""
    if not old_classes:
        return torch.tensor(0.0, device=student_logits.device)
    t = float(temperature)
    s_old = student_logits[:, old_classes] / t
    t_old = teacher_logits[:, old_classes] / t
    log_p_s = F.log_softmax(s_old, dim=1)
    p_t = F.softmax(t_old, dim=1)
    return F.kl_div(log_p_s, p_t, reduction="batchmean") * (t * t)


def estimate_memory_bytes(num_params, n_features, buffer_size, method, n_classes=5):
    """Transparent memory breakdown (bytes) for fair resource comparison on IoT."""
    model_bytes = int(num_params) * 4
    sample_bytes = int(buffer_size) * (int(n_features) * 4 + 8)  # float32 features + int64 label
    extra_buffer_bytes = 0
    reg_or_teacher_bytes = 0
    if method == "derpp":
        # Stores float32 teacher logits + bool valid_mask per buffered sample
        extra_buffer_bytes = int(buffer_size) * (int(n_classes) * 4 + int(n_classes) * 1)
    elif method == "ewc":
        sample_bytes = 0
        reg_or_teacher_bytes = model_bytes * 2  # consolidated theta* + Fisher diagonal
    elif method == "lwf":
        sample_bytes = 0
        reg_or_teacher_bytes = model_bytes  # frozen teacher snapshot
    elif method == "er_kd":
        reg_or_teacher_bytes = model_bytes  # frozen teacher snapshot + replay buffer
    elif method in {"finetune", "joint"}:
        sample_bytes = 0
    total = model_bytes + sample_bytes + extra_buffer_bytes + reg_or_teacher_bytes
    return {
        "model_kb": round(model_bytes / 1024.0, 2),
        "buffer_samples_kb": round(sample_bytes / 1024.0, 2),
        "buffer_logits_kb": round(extra_buffer_bytes / 1024.0, 2),
        "reg_or_teacher_kb": round(reg_or_teacher_bytes / 1024.0, 2),
        "total_kb": round(total / 1024.0, 2),
    }
