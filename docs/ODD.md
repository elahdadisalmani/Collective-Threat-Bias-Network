# Model description following the ODD protocol

*Supplementary Section S1 of the article. The description follows the ODD protocol (Grimm et al., 2020).*

## 1. Purpose and patterns

The model asks whether experience-dependent adaptation of individual threat processing, combined with adaptive social ties, can generate collective threat states without population-level rules. It is a theoretical model and is not calibrated to a specific society. It is evaluated by the following qualitative patterns, which are stylized descriptions of collective threat dynamics and have not been tested against empirical data: (i) low resting activation in the absence of threat; (ii) a threshold-like response of collective activation to environmental threat; (iii) history dependence of the collective state (hysteresis); (iv) persistence of elevated activation after an acute crisis at a residual threat level; (v) spread of activation from exposed to unexposed agents only under sufficiently strong social coupling.

## 2. Entities, state variables, and scales

*Agents* ($N=150$ unless stated) are connected by a directed weighted network. Dynamic state variables of agent $i$: threat activation $A_i$, accumulated threat bias $B_i$, threat sensitivity $S_i$, cognitive regulation $C_i$, and social homeostatic capacity $H_i$, all in $[0,1]$. Static traits: social influence $I_i$, appraisal threshold $\theta_i$, baseline sensitivity $S_{0i}$, baseline regulation $C_{0i}$, baseline homeostatic capacity $H_{0i}$, and an exposure indicator $s_i\in\{0,1\}$. *Ties*: a directed tie from $j$ to $i$ with weight $W_{ij}\in[0,1]$ and an adjacency indicator $a_{ij}$ that does not change; $W_{ii}=0$. *Environment*: a global environmental threat $E(t)$, a scalar input specified by the experiment. There is no spatial structure other than the network. One time step is an abstract unit with no physical duration; simulations last 400–3000 steps.

## 3. Process overview and scheduling

Time advances in discrete steps with synchronous updating. In each step: (1) $E(t)$ is set; (2) each agent computes its social input $N_i$ from the activations and biases of the agents that influence it (Eq. 1); (3) each agent computes its perceived threat $P_i$ (Eq. 2); (4) all agents and ties then update simultaneously from the values of the current step: activation (Eq. 3), bias (Eq. 4), sensitivity (Eq. 5), regulation and homeostatic capacity (Eq. 6a,b), and tie weights (Eq. 7); (5) population-level measures are stored. No process is executed in random order.

## 4. Design concepts

*Basic principles.* Sensitization (accumulated threat raises responsiveness and weakens regulation), regulation and buffering that oppose activation, and homophily-based plasticity of social ties.

*Emergence.* Bistability, hysteresis, persistence of elevated activation, and spread to unexposed agents emerge from the interaction of adaptive agents; none is imposed.

*Adaptation.* Agents adapt $S_i$, $C_i$, and (when $\psi>0$) $H_i$ as functions of their accumulated bias; ties adapt through Hebbian strengthening between agents with high bias, weakening between agents with different bias, and relaxation toward their initial weight.

*Objectives, learning, prediction.* Agents have no objectives and make no predictions; adaptation is a fixed rule and not goal-directed learning.

*Sensing.* Agents sense the environmental threat only if exposed ($s_i=1$) and the activation and bias of the agents that influence them.

*Interaction.* Through weighted directed ties (social input).

*Stochasticity.* Used only in initialization (network generation, traits, initial states, choice of exposed agents); the dynamics are deterministic.

*Collectives.* None are represented explicitly; connected clusters of active agents are identified in the analysis.

*Observation.* Collective threat activation and bias, their variances, the supra-threshold fraction, the susceptibility, the recovery time, the hysteresis loop area, the fraction of activated unexposed agents, and the size of the largest cluster of active agents (Section 2.5 of the article).

## 5. Initialization

A network of $N$ agents with mean degree about 8 is generated: Erdős–Rényi directed with connection probability $8/(N-1)$; Watts–Strogatz with rewiring probability 0.1; Barabási–Albert with $m=4$ (the last two have reciprocal ties). Initial weights are $W_{ij}(0)=a_{ij}w_{ij}$ with $w_{ij}\sim U(0.05,0.12)$. Traits are drawn independently: $S_{0i}\sim N(0.55,0.08)$, $C_{0i}\sim N(0.65,0.08)$, $I_i\sim N(0.70,0.10)$, $H_{0i}\sim N(H_0,0.08)$, each clipped to $[0,1]$, and $\theta_i\sim N(0.45,0.05)$. Initial states: $A_i(0)\sim U(0,0.1)$ and $B_i(0)\sim U(0,0.04)$; for the long-run tests from a high-activation state, both are 0.9 plus normal noise with SD 0.01 (clipped to $[0,1]$). $S_i$, $C_i$, and $H_i$ are computed from $B_i(0)$. All $s_i=1$ under global exposure; under local exposure a random fraction of agents (or the agents with the most ties) has $s_i=1$. Each random seed redraws the network, traits, initial states, and exposed set.

## 6. Input data

No external data are used. The environmental threat $E(t)$ is specified by each experiment as a constant, a step, or a quasi-static sweep.

## 7. Submodels

The submodels are Eqs. (1)–(7) of the article with the parameters of Table 1. Their order, the clipping operator $\Pi$, and the choice of parameter values (exploratory, with the gain $g$ and the link constants $\mu,\nu,\zeta$ set so that resting activation is low and link changes are comparable to the initial weights) are described in Sections 2.3 and 2.4 of the article. A mean-field reduction of the model is described in Section 2.6 of the article. The model is implemented in Python (NumPy, NetworkX) in `natn_model.py`; the experiments and figures are reproduced by the scripts listed in the README.

## Reference

Grimm, V., Railsback, S. F., Vincenot, C. E., Berger, U., Gallagher, C., DeAngelis, D. L., … Ayllón, D. (2020). The ODD protocol for describing agent-based and other simulation models: A second update to improve clarity, replication, and structural realism. *Journal of Artificial Societies and Social Simulation, 23*(2), 7.
