import gym
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import rl_utils
import pickle
import os


class PolicyNet(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(PolicyNet, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return F.softmax(self.fc2(x), dim=1)


class ValueNet(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim):
        super(ValueNet, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class Discriminator(torch.nn.Module):
    """GAIL 判别器：输入 (state, action_onehot)，输出是专家数据的概率"""
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(Discriminator, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim + action_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, 1)

    def forward(self, state, action_onehot):
        cat = torch.cat([state, action_onehot], dim=1)
        x = F.relu(self.fc1(cat))
        return torch.sigmoid(self.fc2(x))


class PPO:
    ''' PPO算法,采用截断方式 '''
    def __init__(self, state_dim, hidden_dim, action_dim, actor_lr, critic_lr,
                 lmbda, epochs, eps, gamma, device):
        self.actor = PolicyNet(state_dim, hidden_dim, action_dim).to(device)
        self.critic = ValueNet(state_dim, hidden_dim).to(device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(),
                                                lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(),
                                                 lr=critic_lr)
        self.gamma = gamma
        self.lmbda = lmbda
        self.epochs = epochs  # 一条序列的数据用来训练轮数
        self.eps = eps  # PPO中截断范围的参数
        self.device = device
        self.action_dim = action_dim

        # GAIL 判别器（可选，调用 enable_gail 后生效）
        self.discriminator = None
        self.discriminator_optimizer = None

    def enable_gail(self, hidden_dim, disc_lr=1e-3):
        """启用 GAIL 模式，初始化判别器"""
        state_dim = self.actor.fc1.in_features
        self.discriminator = Discriminator(state_dim, hidden_dim, self.action_dim).to(self.device)
        self.discriminator_optimizer = torch.optim.Adam(
            self.discriminator.parameters(), lr=disc_lr)

    def take_action(self, state):
        state = torch.tensor([state], dtype=torch.float).to(self.device)
        probs = self.actor(state)
        action_dist = torch.distributions.Categorical(probs)
        action = action_dist.sample()
        return action.item()

    def update(self, transition_dict, expert_states=None, expert_actions=None):
        states = torch.tensor(transition_dict['states'],
                              dtype=torch.float).to(self.device)
        actions = torch.tensor(transition_dict['actions']).view(-1, 1).to(
            self.device)
        rewards = torch.tensor(transition_dict['rewards'],
                               dtype=torch.float).view(-1, 1).to(self.device)
        next_states = torch.tensor(transition_dict['next_states'],
                                   dtype=torch.float).to(self.device)
        dones = torch.tensor(transition_dict['dones'],
                             dtype=torch.float).view(-1, 1).to(self.device)

        # ---- GAIL 模式：用判别器 reward 替换环境 reward ----
        if self.discriminator is not None and expert_states is not None:
            # 步骤1：更新判别器
            actions_onehot = F.one_hot(actions.squeeze(1), self.action_dim).float()
            expert_s = torch.tensor(expert_states, dtype=torch.float).to(self.device)
            expert_a = torch.tensor(expert_actions, dtype=torch.long).to(self.device)
            expert_a_onehot = F.one_hot(expert_a, self.action_dim).float()

            # 专家标签=1，策略标签=0
            expert_preds = self.discriminator(expert_s, expert_a_onehot)
            policy_preds = self.discriminator(states, actions_onehot.detach())
            disc_loss = (
                F.binary_cross_entropy(expert_preds, torch.ones_like(expert_preds)) +
                F.binary_cross_entropy(policy_preds, torch.zeros_like(policy_preds))
            )
            self.discriminator_optimizer.zero_grad()
            disc_loss.backward()
            self.discriminator_optimizer.step()

            # 步骤2：用判别器输出替换 reward
            # D(s,a)→1 表示像专家，reward = -log(1-D(s,a)) 越大越好
            with torch.no_grad():
                actions_onehot2 = F.one_hot(actions.squeeze(1), self.action_dim).float()
                rewards = -torch.log(
                    1 - self.discriminator(states, actions_onehot2) + 1e-8)

        # ---- 原 PPO 更新逻辑（reward 来源已在上面替换）----
        td_target = rewards + self.gamma * self.critic(next_states) * (1 - dones)
        td_delta = td_target - self.critic(states)
        advantage = rl_utils.compute_advantage(self.gamma, self.lmbda,
                                               td_delta.cpu()).to(self.device)
        old_log_probs = torch.log(self.actor(states).gather(1,
                                                            actions)).detach()

        for _ in range(self.epochs):
            log_probs = torch.log(self.actor(states).gather(1, actions))
            ratio = torch.exp(log_probs - old_log_probs)
            surr1 = ratio * advantage
            surr2 = torch.clamp(ratio, 1 - self.eps,
                                1 + self.eps) * advantage  # 截断
            actor_loss = torch.mean(-torch.min(surr1, surr2))  # PPO损失函数
            critic_loss = torch.mean(
                F.mse_loss(self.critic(states), td_target.detach()))
            self.actor_optimizer.zero_grad()
            self.critic_optimizer.zero_grad()
            actor_loss.backward()
            critic_loss.backward()
            self.actor_optimizer.step()
            self.critic_optimizer.step()


# ==================== 超参数 ====================
actor_lr = 1e-3
critic_lr = 1e-2
num_episodes = 500
hidden_dim = 128
gamma = 0.98
lmbda = 0.95
epochs = 10
eps = 0.2
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

env_name = 'CartPole-v0'
env = gym.make(env_name)
env.seed(0)
torch.manual_seed(0)
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n

expert_data_path = 'expert_data.pkl'

# ==================== 阶段一：纯 PPO 训练并收集专家数据 ====================
if not os.path.exists(expert_data_path):
    print("=== 阶段一：纯 PPO 训练，收集专家数据 ===")
    ppo_agent = PPO(state_dim, hidden_dim, action_dim, actor_lr, critic_lr,
                    lmbda, epochs, eps, gamma, device)
    return_list = rl_utils.train_on_policy_agent(env, ppo_agent, num_episodes)

    # 绘制纯 PPO 训练曲线
    episodes_list = list(range(len(return_list)))
    plt.plot(episodes_list, return_list)
    plt.xlabel('Episodes')
    plt.ylabel('Returns')
    plt.title('PPO (Expert) on {}'.format(env_name))
    plt.show()

    # 用训练好的 PPO 收集专家轨迹（只保存 state, action）
    print("=== 收集专家数据中 ===")
    expert_data = {'states': [], 'actions': []}
    for _ in range(50):  # 收集50条专家轨迹
        state = env.reset()
        done = False
        while not done:
            action = ppo_agent.take_action(state)
            expert_data['states'].append(state)
            expert_data['actions'].append(action)
            next_state, _, done, _ = env.step(action)
            state = next_state
    with open(expert_data_path, 'wb') as f:
        pickle.dump(expert_data, f)
    print(f"专家数据已保存至 {expert_data_path}，共 {len(expert_data['states'])} 条 (s,a) 对")

# ==================== 阶段二：GAIL-PPO 训练 ====================
print("=== 阶段二：GAIL-PPO 训练 ===")
with open(expert_data_path, 'rb') as f:
    expert_data = pickle.load(f)
expert_states = np.array(expert_data['states'])
expert_actions = np.array(expert_data['actions'])

gail_agent = PPO(state_dim, hidden_dim, action_dim, actor_lr, critic_lr,
                 lmbda, epochs, eps, gamma, device)
gail_agent.enable_gail(hidden_dim, disc_lr=1e-3)

# 自定义训练循环（在 update 时传入专家数据）
from tqdm import tqdm
gail_return_list = []
for i in range(10):
    with tqdm(total=int(num_episodes / 10), desc='GAIL Iteration %d' % i) as pbar:
        for i_episode in range(int(num_episodes / 10)):
            episode_return = 0
            transition_dict = {'states': [], 'actions': [], 'next_states': [],
                               'rewards': [], 'dones': []}
            state = env.reset()
            done = False
            while not done:
                action = gail_agent.take_action(state)
                next_state, reward, done, _ = env.step(action)
                transition_dict['states'].append(state)
                transition_dict['actions'].append(action)
                transition_dict['next_states'].append(next_state)
                transition_dict['rewards'].append(reward)
                transition_dict['dones'].append(done)
                state = next_state
                episode_return += reward
            gail_return_list.append(episode_return)

            # 随机采样与当前轨迹等量的专家数据
            traj_len = len(transition_dict['states'])
            indices = np.random.randint(0, len(expert_states), size=traj_len)
            gail_agent.update(transition_dict,
                              expert_states[indices],
                              expert_actions[indices])

            if (i_episode + 1) % 10 == 0:
                pbar.set_postfix({
                    'episode': '%d' % (num_episodes / 10 * i + i_episode + 1),
                    'return': '%.3f' % np.mean(gail_return_list[-10:])
                })
            pbar.update(1)

# 绘制 GAIL-PPO 训练曲线
episodes_list = list(range(len(gail_return_list)))
plt.plot(episodes_list, gail_return_list)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('GAIL-PPO on {}'.format(env_name))
plt.show()

mv_return = rl_utils.moving_average(gail_return_list, 9)
plt.plot(episodes_list, mv_return)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('GAIL-PPO on {}'.format(env_name))
plt.show()