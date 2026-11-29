"""训练循环: warm-up、损失记录、梯度审计钩子。"""


class Trainer:
    def __init__(self, config):
        raise NotImplementedError

    def train(self):
        """训练并返回逐 epoch 的损失分量记录。"""
        raise NotImplementedError
