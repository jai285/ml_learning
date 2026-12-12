from email.policy import Policy

import numpy as np

class GridWorld:
    def __init__(self):
        self.ground=np.array([["F","F","F","S","F"],
                        ["F","B","F","F","G"],
                        ["F","P","S","T","F"],
                        ["F","F","F","F","F"],
                        ["S","F","F","F","F"]])
        self.action=np.array([0,1,2,3])
        self.n_states=25
        self.n_action=4
        self.Reward=self._build_rewards();
        self.row,self.col=self.ground.shape
        self.deltas = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
        self.slips = {0: (2, 3), 1: (3, 2), 2: (1, 0), 3: (0, 1)}
        self.terminal_tiles = {"G", "P", "T"}
        self.is_terminal = np.array([tile in self.terminal_tiles for tile in self.ground.flatten()])
        self.P = self._build_transitions()
        self.validate()
    def printboard(self):
        print(self.ground)
    def _build_rewards(self)->np.ndarray:
        reward_lookup = {
                "G": 10.0,
                "P": -10.0,
                "T": 2.0,
                "B": 0.0,
                "F": -0.04,
                "S": -0.04,
            }
        flat_proj=np.asarray(self.ground).flatten()
        reward=np.array([reward_lookup[tile] for tile in flat_proj], dtype=float)
        return reward

    def _get_next_state(self, s, action):
        r, c = divmod(s, self.col)       # s=5row+col
        dr, dc = self.deltas[action]
        nr, nc = r + dr, c + dc

        if nr < 0 or nr >= self.row or nc < 0 or nc >= self.col:
            return s
        if self.ground[nr, nc] == "B":
            return s

        return nr * self.col + nc        # convert back to flat index

    def _build_transitions(self):
        P = np.zeros((self.n_states, self.n_action, self.n_states), dtype=float)
        flat_ground = self.ground.flatten()

        for s in range(self.n_states):
            tile = flat_ground[s]

            if tile in self.terminal_tiles or tile == "B":
                for a in self.action:
                    P[s, a, s] = 1.0
                continue

            if tile == "S":
                p_main, p_slip = 0.5, 0.25
            else:
                p_main, p_slip = 0.8, 0.1

            for a in self.action:
                left_a, right_a = self.slips[a]
                outcomes = [(a, p_main), (left_a, p_slip), (right_a, p_slip)]

                for move, prob in outcomes:
                    s_next = self._get_next_state(s, move)
                    P[s, a, s_next] += prob

        return P
    def validate(self):
        assert self.Reward.shape == (self.n_states,)
        assert self.P.shape == (self.n_states, self.n_action, self.n_states)
        assert np.allclose(self.P.sum(axis=2), 1.0), "Probabilities don't sum to 1!"


class MDP_solver:
    def __init__(self,env,gamma,theta):
        self.env=env
        self.gamma=gamma
        self.theta=theta
        #choice will have input 1 for value itr and 0 for policy itr
        #input S,A,P,R
        #outputs the tuple V*,pi*,itr count

    def policy_itr(self):
        S = range(self.env.n_states)
        A = self.env.action
        Prob = self.env.P
        R = self.env.Reward
        V = np.zeros(self.env.n_states, dtype=float)
        policy = np.zeros(self.env.n_states, dtype=int)
        itr_count = 0

        while True:
            itr_count += 1
            delta = float("inf")
            while delta > self.theta:
                old_V = V.copy()
                for s in S:
                    if self.env.is_terminal[s]:
                        V[s] = R[s]
                        continue
                    a = policy[s]
                    V[s] = R[s] + self.gamma * sum(Prob[s, a, s_next] * old_V[s_next] for s_next in S)
                    delta = np.max(np.abs(V - old_V))
            new_policy = np.zeros(self.env.n_states, dtype=int)
            for s in S:
                Z = {a: sum(Prob[s, a, s_next] * V[s_next] for s_next in S)   for a in A}
                new_policy[s] = max(Z, key=Z.get)

                # 3. Stop when policy stops changing
            if np.array_equal(new_policy, policy):
                break
            policy = new_policy
        print(itr_count)
        print(V)
        print(policy)
        return itr_count, V, policy

    def value_itr(self):
        #....
        S=range(self.env.n_states)
        A=self.env.action
        Prob=self.env.P
        R=self.env.Reward
        #V={s:0 for s in S} dictionary
        V=np.zeros(self.env.n_states,dtype=float)
        policy=np.zeros(self.env.n_states,dtype=int)
        delta=float("inf") #infinity so that loop runs at least once
        itr_count=0
        while  delta >self.theta :
            old_V=V.copy()
            itr_count+=1
            for s in S:
                if self.env.is_terminal[s]:
                    V[s]=R[s]
                    continue
                Q={}  # Q is just V pi

                for a in A:
                    Q[a]=R[s]+self.gamma*sum((Prob[s,a,s_next])*old_V[s_next] for s_next in S)
                V[s]=max(Q.values())

            delta=np.max(np.abs(V-old_V))

        for s in S:
            Z={a: sum(Prob[s,a,s_next]*V[s_next] for s_next in S) for a in A}
            policy[s]=max(Z, key=Z.get)
        print(itr_count)
        print(V)
        print(policy)
        return itr_count,V,policy



env = GridWorld()
solver=MDP_solver(env,0.9,10**-6)
solver.value_itr()
solver.policy_itr()
# env.printboard()
# print(env.Reward, env.Reward.shape)
