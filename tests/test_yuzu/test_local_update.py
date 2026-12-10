
import copy
import torch
import yuzu
from torch.optim.lr_scheduler import LinearLR
from torch import nn

# from tqdm import tqdm


def test_linear():
    iter = 100
    yuzu.sampler.SvmDataSampler.set_data_dtype(torch.float32)
    # A simple test on Mushrooms dataset.
    s = yuzu.sampler.Mushrooms(10)

    agent = yuzu.Agent(id="id",
                     torch_model=(l := yuzu.nets.LinearModel(s.feature_space)),
                     dataset=s.get_train_datasets()[0],
                     optimizer=(o := torch.optim.SGD(l.parameters(),
                                                     lr=1)),
                     lr_scheduler=LinearLR(o,
                                           start_factor=1,
                                           end_factor=0,
                                           total_iters=iter),
                  )

    lu = yuzu.LocalUpdateTorch(num_epochs=1,
                                  num_steps=1,
                                  loss_func=torch.nn.BCEWithLogitsLoss)
    prev_loss = torch.inf
    # for i in (pbar := tqdm(range(iter))):
    for i in range(iter):

        loss = lu.train(agent)
        # loss = lu.evaluate_loss(agent)
        # pbar.set_description(f"{loss:.10f}")
        delta = loss - prev_loss
        assert delta < 0.0 # Ensure that previous loss was larger
        agent.lr_scheduler.step()
        prev_loss = loss

    # assert -delta < 1e-5

def test_classification():
    iter = 100
    # A simple test on Mushrooms dataset.
    s = yuzu.sampler.Mnist(1,fraction_of_dataset=0.01)

    agent = yuzu.Agent(id="id",
                     torch_model=(l := yuzu.nets.SingleLayer(feature_space = s.feature_space,
                                                             num_classes=s.number_of_classes)),
                     dataset=s.get_train_datasets()[0],
                     optimizer=(o := torch.optim.SGD(l.parameters(),
                                                     lr=0.1,
                                                     weight_decay=5e-4)),
                     lr_scheduler=LinearLR(o,
                                           start_factor=1,
                                           end_factor=0,
                                           total_iters=iter),
                  )
    # server = yuzu.Server(copy.deepcopy(l),s.get_test_dataset())
    lu = yuzu.FedAvg(num_epochs=1,
                                  num_steps=1,
                                  )
    prev_loss = torch.inf
    for i in range(iter):
    # for i in (pbar := tqdm(range(iter))):

        loss = lu.train(agent)
        # server.torch_model.load_state_dict(agent.torch_model.state_dict())
        # acc,loss = lu.evaluate_accuracy(server)
        # pbar.set_description(f"{loss:.10f},acc={acc:.3f}")
        delta = loss - prev_loss
        assert delta < 0.0

        agent.lr_scheduler.step()
        prev_loss = loss


if __name__ == "__main__":
    test_classification()
