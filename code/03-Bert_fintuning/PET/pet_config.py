# coding:utf-8
import torch
import sys
# print(sys.path)


class ProjectConfig(object):
    def __init__(self):
        self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu' # windows电脑/linux服务器
        self.pre_model = r'D:\workspace\code\projects\ai\llm_project\code\03-Bert_fintuning\预训练模型\bert-base-chinese'
        self.train_path = r'D:\workspace\code\projects\ai\llm_project\code\03-Bert_fintuning\PET\data\train.txt'
        self.dev_path = r'D:\workspace\code\projects\ai\llm_project\code\03-Bert_fintuning\PET\data\dev.txt'
        self.prompt_file = r'D:\workspace\code\projects\ai\llm_project\code\03-Bert_fintuning\PET\data\prompt.txt'
        self.verbalizer = r'D:\workspace\code\projects\ai\llm_project\code\03-Bert_fintuning\PET\data\verbalizer.txt'
        self.max_seq_len = 512
        self.batch_size = 8
        self.learning_rate = 5e-5
        self.weight_decay = 0
        self.warmup_ratio = 0.06
        self.max_label_len = 2
        self.epochs = 50
        self.logging_steps = 1
        self.valid_steps = 10
        self.save_dir = r'D:\workspace\code\projects\ai\llm_project\code\03-Bert_fintuning\PET\checkpoints'


if __name__ == '__main__':
    pc = ProjectConfig()
    print(pc.prompt_file)
    print(pc.pre_model)
