"""单 batch 梯度审计。任何一条不满足都不许进入正式训练。

检查项:
  1. loss 有限;
  2. loss.requires_grad == True;
  3. 每个参数梯度非零且有限;
  4. optimizer.step() 之后参数发生变化;
  5. 无 NaN / 空簇。
"""


def main():
    raise NotImplementedError


if __name__ == "__main__":
    main()
