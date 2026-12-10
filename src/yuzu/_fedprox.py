from typing import Optional
import torch
from ._agent import Agent
from ._fedavg import FedAvg

class FedProx(FedAvg):
    use_analytical_grad = True

    def __init__(self, mu,*args,**kwargs):
        self.mu = mu
        super().__init__(*args,**kwargs)
    

    def train(self, agent: Agent,
              device:torch.device = None,
              **kwargs) -> float:

        if device is None:
            device = self.default_device
            
        # Non-blocking only onto an accelerator: CPU training would read unfinished copies.
        agent.to(device, non_blocking=device.type != "cpu")
        agent.torch_model.train()

        sample_count = []
        batch_losses = []
        w_start = {key: param.detach().clone() for key, param in agent.torch_model.named_parameters() if param.requires_grad}
        for (data, targets) in self.batcherizer(agent.dataset,**kwargs):

            agent.optimizer.zero_grad()

            loss = self._compute_grad(agent, data, targets, device)

            if self.use_analytical_grad:
                # Analytical gradient approach (more efficient)
                # Compute proximal term value for logging (without building computation graph)
                with torch.no_grad():
                    proximal_term_value = sum(
                        self.mu/2 * torch.sum((param - w_start[key])**2)
                        for key, param in agent.torch_model.named_parameters()
                        if param.requires_grad
                    ).item()

                # Add analytical gradient of proximal term: mu * (w - w_start)
                [param.grad.add_(self.mu * (param - w_start[key]))
                 for key, param in agent.torch_model.named_parameters()
                 if param.requires_grad]
            else:
                # Autograd approach (uses backward pass)
                proximal_term = sum(
                    self.mu/2 * torch.sum((w_start[key] - param)**2)
                    for key, param in agent.torch_model.named_parameters()
                    if param.requires_grad
                )
                proximal_term.backward()
                proximal_term_value = proximal_term.item()

            # After all gradients, do the step
            agent.optimizer.step()

            # if loss is tensor do and .item()
            if isinstance(loss, torch.Tensor):
                loss = loss.item()

            batch_losses.append(loss + proximal_term_value)
            sample_count.append(len(targets))

        batch_losses = torch.tensor(batch_losses)
        sample_count = torch.tensor(sample_count,dtype=batch_losses.dtype)
        total_samples = torch.sum(sample_count)
        epoch_loss = torch.dot(batch_losses,sample_count/total_samples)
        epoch_loss = epoch_loss.item()


        if len(batch_losses) != self.steps_in_most_recent_training:
            raise Exception(
                f"Number of batches does not match, {len(batch_losses)} != {self.steps_in_most_recent_training}...")

        self._finish_training(agent)

        # Free the starting weights from GPU memory
        del w_start

        #agent.torch_model.to(self.default_device)
        return epoch_loss
    
    def export_config(self, d:Optional[dict] = None) -> dict:
        d = super().export_config(d)
        d["algorithm"] = "FedProx"
        d["mu"] = self.mu
        return d