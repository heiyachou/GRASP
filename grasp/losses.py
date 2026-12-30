import torch
import torch.nn.functional as F


def link_bce_loss(predictions, labels):
    return F.binary_cross_entropy(torch.sigmoid(predictions), labels)


def _contrast_terms(anchor, target, neighbor_mask, tau):
    anchor = F.normalize(anchor, dim=1)
    target = F.normalize(target, dim=1)
    mask = neighbor_mask.to(device=anchor.device, dtype=torch.bool)
    eye = torch.eye(mask.size(0), device=anchor.device, dtype=torch.bool)
    neighbor = mask & ~eye

    intra_logits = anchor @ anchor.T / tau
    inter_logits = anchor @ target.T / tau
    intra_all = intra_logits.masked_fill(eye, float("-inf"))
    all_logits = torch.cat([intra_all, inter_logits], dim=1)

    intra_positive = intra_logits.masked_fill(~neighbor, float("-inf"))
    inter_positive = inter_logits.masked_fill(~(neighbor | eye), float("-inf"))
    positive_logits = torch.cat([intra_positive, inter_positive], dim=1)
    positive_count = (neighbor.sum(dim=1) * 2 + 1).float()
    return all_logits, positive_logits, positive_count


def graph_hypergraph_neighbor_contrast(
    z_student,
    z_hyper,
    neighbor_mask,
    tau=0.5,
):
    def one_direction(anchor, target):
        all_logits, positive_logits, positive_count = _contrast_terms(
            anchor, target, neighbor_mask, tau
        )
        loss = torch.logsumexp(all_logits, dim=1) - torch.logsumexp(positive_logits, dim=1)
        loss = loss + torch.log(positive_count)
        return loss.mean()

    return 0.5 * (one_direction(z_student, z_hyper) + one_direction(z_hyper, z_student))
