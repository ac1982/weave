# Can Intelligence Emerge from Structured Complexity Through Experience?

#### Building and studying the Weave recurrent cortex

**Alex Chiang (AC)** · PulseWeave Lab · <ac@fabtek.cn> · 20 December 2026

## Abstract

If intelligence can emerge when a sufficiently complex system interacts with its environment, which abilities should we expect to find along very different architectural paths?

We treat architecture as a way of organizing complexity and the content and timing of experience as features of the environment. To explore this hypothesis, we built Weave, a heterogeneous recurrent network that updates a fixed-size memory and reads vocabulary scores from local groups of units. Across two generations, models trained stably at scales ranging from roughly one million to over a billion parameters. As both model size and training data increased, the six-task zero-shot mean for Cortex v3.3 rose from 40.29% at 39M parameters to 46.43% at 351M. Three observations stand out.

**Elastic computation in time and space.** The 351M model's mean readout time ranged from 2.98 to 3.71 recurrent steps across text domains. Of 64 regions, between 13 and 21.25 were active per token on average across steps in the final snapshot. Wider recruitment correlated with larger local prediction errors.

**Rapid emergence at small scale.** We trained separate 1.52M-parameter models on 18 symbolic tasks. On seven tasks, all three seeds exceeded 95% paired accuracy on both standard and transfer tests. The earliest observed crossing on standard validation came after 96 updates, or 6,144 training examples.

**Diverging learning trajectories.** Two copies of a trained model began with identical weights, optimizer state and predictions. After equally many further updates, the copy that saw fresh graphs passed 1 of 256 four-hop cases. The copy that revisited earlier graphs passed 235.

Together these findings suggest two complementary questions. Which abilities recur across different architectures? Which depend on the particular history of an individual learner?

## Introduction

A successful architecture can shape our idea of what intelligence ought to look like. The Transformer offers a well-traveled route to language competence. How much of what we encounter on that route would we find if information flowed very differently?

We call our approach the *south face* of the same mountain. Where two routes lead to a similar ability, we can question whether the features peculiar to either route are essential. Where one design makes a skill easier to acquire and another makes it harder, the disagreement may tell us more than an average score.

The hypothesis concerns a connection between structure and experience. Regularities in the environment might shape functionally similar internal states in systems organized in different ways. A falling object, for example, follows the same path regardless of the language used to describe it. What would a learner need to retain from that event to recognize the relation again?

We examine this question at three scales. Within one token, we follow the paths a signal can take. Over a training run, we ask how the order of experience shapes later behavior. Finally, we change one relation in a previously unseen world and ask whether the learner changes precisely the answers that depend on it.

## 1   How is complexity organized?

### 1.1   Leaving room for different solutions

Suppose a learner remembers which access code belongs to each of two people. Swap the codes. Both answers should change, while the code of a third person should stay the same. We can specify this behavior precisely while leaving open how the learner distinguishes the people. Distinct units might encode them, or the same units might respond differently in different contexts. Once the system learns the task, we can investigate its solution.

An early Weave design gave every node exactly three outgoing edges. This made parallel computation convenient. It also ruled out the formation of hubs. Redistributing the same number of edges changes which signals can meet and which can return. This example captures what we mean by *structured complexity*. The resources available to a system matter, as do the interactions those resources permit. We explore four design choices.

**Connectivity.** Local processing takes place in groups of units called microcolumns. They differ in size. Hubs pool signals across groups, and longer connections link distant regions. Each region's input and threshold help determine whether it participates in a given update.

**Recurrence.** After finding that A points to B, a learner can use B to ask the next question without waiting for another symbol. We call one internal update a *tick*. A token can trigger several ticks.

**Local expression.** A learner can respond to a motion before knowing its name. In Weave, each vocabulary item draws its score from a local set of units, its *territory*. The vocabulary and initial assignment are given. The architecture permits changes to membership, and learning shapes which experiences elicit a word.

**Development.** A fall, the sound of impact and the word that describes it can belong to one event. By introducing sensory experience early and increasing the share of narrative, reasoning and dialogue later, we can ask whether that shared event helps connect different forms of expression.

### 1.2   One token through Cortex v3.3

![Information flow within and across tokens](figures/cortex.svg)

*Architecture. Blue arrows trace the matrix memory. Dark arrows trace computation within a token. Ticks 2–4 share an update rule.*

Consider the equals sign at the end of a graph query. On tick 1, each memory head performs a two-step DeltaProduct update. Write the resulting matrices collectively as $B_t$. Later ticks form queries from the preceding local state. Suppressing routing and normalization, their dependencies are

$$q_k=Q(h_{k-1}),\qquad h_k=F(h_{k-1},\mathrm{Read}(B_t,q_k),x_t),\quad k=2,3,4.$$

The same memory can answer different questions because the state asking them changes. For word $v$, the local contribution at tick $k$ is $u_{k,v}=\sum_{i\in G_v}a_{vi}h_{k,i}$, where $G_v$ denotes its territory. Halting weights combine tick potentials into the scores for next-token prediction. This removes a separately trained dense vocabulary projection. Language pretraining backpropagates only cross-entropy on eligible targets. Region-level activity statistics adjust thresholds outside the gradient calculation.

### 1.3   Viability and scaling

Can this organization learn over billions of tokens without a fixed layer stack or a key–value cache that grows with context? Does improvement extend beyond its training objective?

| Cortex v3.3 parameters | Training tokens | Six-task zero-shot mean |
|---|---:|---:|
| 39.3M | 0.4B | 40.29% |
| 83.3M | 2B | 43.83% |
| 351.1M | 7B | 46.43% |

*Both parameter count and token budget increased. Appendix A specifies the six tasks and scoring rule.*

All three runs completed stably. At 351M, the score fell 4.17 percentage points below the line through the two smaller models when plotted against log parameter count. The earlier Cortex v2 completed a 20B-token run at 1.084B parameters. Its different memory design makes that run separate evidence for training at scale.

The 351M model carried 290.5 KB of decoding state even at a context length of 128K tokens. With no separate record for every token, which distinctions from the past can still influence future behavior?

### 1.4   Elastic computation in time and space

Weave can vary how often signals circulate locally and how many regions participate. These are two distinct ways of allocating computation to an input.

![Depth, width and response to threshold changes](figures/fig1.png)

*Figure 1. Left, 16 fixed probes, with 3 correct at two ticks and 5 at four. Center, activity in the 351M model. Right, a separate 32-region experiment varying how often thresholds were relaxed during training.*

**Time.** Mean readout times for reasoning and code, narrative, dialogue and grounded material were 2.98, 3.48, 3.50 and 3.71 ticks, respectively. Reasoning and code had the earliest readout despite their apparent difficulty. Such text includes highly predictable formatting. The intuitive difficulty of a domain and uncertainty at a particular token can rank inputs quite differently.

In the usual four-tick window, readout weight can concentrate on earlier ticks. About 5% of language training updates allow six ticks. Forcing eight or twelve ticks in Figure 1, or a fifth tick on a frozen graph model trained for four in Figure 6, tests extrapolation beyond the respective training schedules. Adaptive early readout is a separate question.

**Space.** All 64 regions participated over the observation period. In the final snapshot, averaging the active count over ticks for each token gave a range of 13 to 21.25 regions and a mean of 16.03. Width correlated positively with local prediction error ($r=0.451$) and weakly negatively with final target negative log-likelihood ($r=-0.136$). The final loss alone tells us little about how many regions participated along the way.

The architecture provides these degrees of freedom. The empirical finding concerns how trained models use them. Mean readout time is the expected tick under the readout weights. An earlier readout saves computation only when execution actually skips subsequent ticks.

## 2   How does experience shape ability?

### 2.1   A shared world before shared words

A banana falls off a table. A speaker of Mandarin and a speaker of English may describe it with entirely different sounds. The motion is the same. If a learner encounters both languages in that world, can it describe a new combination in one language after learning it only in the other?

Our audiovisual curriculum introduced the names of bananas in both languages and showed other fruits falling. We withheld the combination of a banana and a fall. We copied the model and taught both copies in Mandarin. One saw a banana fall. The other saw a pear fall. We then asked for an English description of a silent video made from a held-out photograph.

On one clip, both the model before the lesson and the copy taught about pears said, “The banana is coming closer.” The copy that saw a banana fall said, “The banana is falling.”

Across paired comparisons varying the fruit, action and teaching language, the new lesson improved exact sentence matches in the other language by 17.7 percentage points relative to equally frequent review of familiar combinations. ModernGPT gained 24.8 points. Both architectures could exploit the shared event without a bilingual dictionary. In a text-only test about randomly assigned light colors, cross-language transfer stayed near two-choice chance. The common sensory reference may be essential to the effect we observed.

### 2.2   When should an experience recur?

The first time a learner sees a fall, it may struggle to separate the object from its background. Seeing the same event later, once the object is familiar, may give the learner an opportunity to distinguish the motion.

Language training begins with self-supervised sensory exposure. The curriculum then shifts toward physical interactions, concrete narratives, abstract reasoning and dialogue, with occasional returns to earlier material. In a 30M comparison, replacing abrupt transitions with gradual ones reduced mean validation cross-entropy across four stages from 3.6980 to 3.5356. In a separate experiment with a small sensory pool, validation loss initially fell and then rose steadily as the same material recurred. The value of revisiting an event depends on how often it has already occurred and how many other examples are available.

### 2.3   Two ways to finish at zero

Three 3M five-tick models followed the same training recipe. The first passed 210 fifth-hop graphs by step 16,000. The second passed 211 at step 2,400 and later fell to zero. The third never reliably mastered even the second hop. At the end, almost all readout weight fell on the first tick in the second model and the last tick in the third. A final score of zero conceals the difference between losing a skill and never acquiring it.

Seeds also affected initial wiring. Two initial networks each had 240 directed edges, only 24 of which coincided under the original node numbering. Numbering alone cannot establish functional differences. The seeds also changed the training stream. To isolate the role of later experience, we moved the point of divergence into the lifetime of a single learner.

### 2.4   Starting again from the same moment

In a separate four-tick study we copied the model and optimizer at step 4,000. Predictions agreed on every item. One copy continued with fresh graphs. The other revisited the earlier graphs three times in their original order. Both received the same number of updates.

| Subsequent experience | Step 4,000 | Step 9,600 | Step 16,000 | One extra hop at the end |
|---|---:|---:|---:|---:|
| Fresh graphs | 224 | 0 | 1 | 0 |
| Replay in original order | 224 | 1 | 235 | 130 |

*Table 1. The first three columns test hop four and the last tests hop five. Each score counts graphs out of 256 held-out graphs. The original query and both edge-change queries must all be correct.*

At step 9,600 both paths appeared to have failed. That shared low point gave little indication of how far apart the two copies would finish. This fork establishes an effect of subsequent experience at one starting point. Separating repetition, order and the proportion of new examples requires further comparisons.

## 3   What emerged?

### 3.1   Rapid acquisition at small scale

Consider a minimal state update. A location first stores A, then B. Changing just the final write should change the answer. We count the pair as correct only if the learner answers both versions correctly.

We trained a fresh model for each of 18 symbolic tasks, with three seeds and 73,728 examples per run. On seven tasks, all seeds of the 1.52M model exceeded 95% paired accuracy on both standard and transfer tests. These tasks involved updating a state, choosing an informative query, binding attributes, continuing a pattern, identifying a causal relation, tracking a hidden object and tracking a witness's belief. The earliest observed validation crossing was at step 96. Speed here refers to the number of examples presented. The tasks isolate narrow operations.

On the standard test alone, spatial rotation would look equally impressive. The model answered every familiar pairing of angle and grid location correctly. Recombine the very same angles and locations in unseen ways, and paired accuracy fell to zero. Measuring how quickly the learner succeeded and identifying what it learned required two different exams.

### 3.2   From chains to cycles

Follow a four-node cycle for four steps and you return to the starting point. A model that simply repeats the start will get that question right. We therefore put a four-node and a sixteen-node cycle in the same problem and swapped which cycle contained the start. Now the edges determine when the answer should change.

Trained only on straight chains, 30M Cortex passed 669 of 768 mixed-cycle groups, each requiring four correct answers. ModernGPT and stacked DeltaProduct passed none after the same 256,000 training examples. Both controls still struggled with single hops. The comparison measures acquisition within this budget. It leaves open how well models with matched single-hop skill would compose several hops.

At step 4,000, increasing Cortex from 30M to 80M raised the number of groups passing all twelve queries across three input orders from 499 to 623 out of 768. Mixed-cycle performance fell from 669 to 142 out of 768. Greater robustness to presentation order did not carry over to a new graph topology.

We also gave ModernGPT three different ways to access its first block's representations. At 3M, 10M and 30M parameters, all three variants scored 0/768 on the original four-query graph test after 256,000 examples. Access to an early representation alone did not produce reliable traversal within that budget.

Did Cortex actually use the repeated queries made possible by its architecture? Across three trained checkpoints, retaining only the three later memory reads at the equals sign preserved every answer and the original score of 765/768 groups. Removing each read in turn left 1, 0 and 0 passing groups. Reusing the first readout three times also left zero.

We then crossed the second edges of two chains while holding the question fixed. We transferred only the memory at the equals sign from one graph to the other. Among directions answered correctly on both original inputs, 9,185 of 9,186 answers that should have changed did change. All 3,072 that should have stayed fixed did so. The access-code example in Section 1 now has an internal counterpart. We can point to a state that carried the relevant distinction and to the moments when the model used it.

### 3.3   From symbols to perception and action

Visual attribute binding transferred to a new layout, with 98.18% of groups passing all four combinations of image and question. Object permanence, nearly perfect in symbolic form, fell to zero paired accuracy with raw pixels. Symbols already divide a scene into objects. Without that help, the learner must discover what persists before it can say where it went.

In a flight simulator, the model also chose where to look. Actions changed the observations that followed. Across five architectures, three seeds and 30,720 flights, Cortex carried 69.8 KB of state and intercepted both targets in 30.1% of paired three-hop trials. Extending the blind interval to 96 movement tokens yielded 29.7%. Adding one more handoff behind an occlusion reduced the score to 11.6%. Maintaining a state for longer and updating it correctly one more time had markedly different costs.

### 3.4   Which conditions changed the outcome?

**What feedback does the world provide?** If a controller learns only whether to turn left or right, the wrong target can still imply the correct turn. In a single-seed diagnostic, none of the five architectures exceeded 2.3% paired interception. The architectures separated when the model selected observation windows and waypoints while a local controller executed turns. This changed both supervision and control. We cannot attribute the difference to either alone.

**What relationships survive a lesson?** In a hidden-ball task one learner mastered three component skills involving sealed boxes, empty containers and visible motion. It could even infer where the ball actually went. Yet it passed none of 256 groups of twelve questions about what two witnesses believed. After training on complete events, one of three learners passed all 256 groups. The others passed none. Separating the skills may also separate the crucial relationship between a particular witness and the moment a movement occurred.

**What survives new learning?** Cortex 7 is a separate experimental variant with 16 microcolumns, each connected to three fixed neighbors and maintaining its own matrix memory. We selected a learner before branching its training. One copy learned new names while another continued the previous lesson. The first passed 167 more groups on a mixed-name test but 343 fewer on an old-name test, each out of 1,024. A score on new names alone would have hidden the cost.

### 3.5   Where does depth occur?

Going from A to B and then from B to C permits reuse of a single query operation. Reading a sentence may require later words to access intermediate combinations built up across several levels. Where the computation occurs can matter as much as how often it repeats.

In Cortex v3.3 later ticks can change the current judgment, but they cannot revise the matrix already passed forward by the first tick. With about 39M parameters, identical training tokens and the same optimizer, Cortex reached validation cross-entropy of 3.4198. A ten-layer model using the same memory operator reached 3.1867. It also used independent layer weights, dense feedforward computation and a dense vocabulary readout tied to the input embeddings. ModernGPT reached 3.1416. In a narrower comparison between recurrent models with dense readouts, increasing cross-token writes from one to four lowered cross-entropy from 3.3620 to 3.2619.

Repeated queries within a token and successive updates across tokens may support different functions. Simply running a fifth tick on nine frozen four-tick Cortex checkpoints corrected 8 responses and spoiled 3,010 of 13,824 fourth-hop responses. A sharper test would vary query count and cross-token writes independently during training, holding readout and parameter sharing fixed. If both changes improved language modeling and traversal in tandem, the proposed division of labor would become less convincing.

## Discussion   How general is emergence?

The same physical event can help different architectures connect two languages. Yet two copies of a learner that once tracked four hops can arrive at almost opposite outcomes. The first result invites us to search for shared conditions across architectures. The second makes the history of the learner part of the explanation.

Where, exactly, is the threshold in the opening hypothesis? A learner may increasingly distinguish two people's codes while still favoring one answer. Its paired accuracy can stay at zero until the distinction overcomes that preference. The score can then jump even if the underlying response grew smoothly. Detecting an internal transition requires following continuous responses, counterfactual behavior and interventions throughout training.

Weave shows that several abilities can develop without a fixed layer stack or a separate dense vocabulary head. Both routes still share gradient learning, predictive objectives and substantial human design. How far the hypothesis extends will depend on which abilities recur as we relax those shared assumptions.

## Appendix A   Scale and individual trajectories

**Cortex v3.3 language configurations**

| Parameters | Regions | Microcolumns | Width (`d_node`) | Memory heads | Vocabulary |
|---|---:|---:|---:|---:|---:|
| 39.3M | 16 | 416 | 64 | 4 | 24,576 |
| 83.3M | 32 | 256 | 128 | 8 | 24,576 |
| 351.1M | 64 | 1,024 | 128 | 8 | 24,576 |

Each memory head maintains a 64 × 64 matrix. These specifications apply to the language runs. The threshold study in Figure 1 and the specialized models in Section 3 use separate configurations.

![Measured scaling and language comparisons](figures/fig2.png)

*Figure 2. Circles mark observed training endpoints. The cross projects the first two scores to 351M on a log parameter axis (50.59%). At right, all models have about 39M parameters. The first three saw 400M tokens. The last saw 1.2B and cost about 29% less than the first (USD 1.67 versus 2.34).*

**Zero-shot evaluation.** LAMBADA-OpenAI, PIQA, HellaSwag, ARC-Easy, WinoGrande and SciQ each receive equal weight. We use `acc_norm` when available and `acc` otherwise, convert to percentages and take the arithmetic mean. This rule applies throughout, including Table 4. The projection gap uses archived precision before rounding.

**Other evaluations.** The 351M model reached validation cross-entropy of 2.0807 on reasoning and code. In a separate ARC-AGI evaluation, demonstrations reduced target negative log-likelihood on 72 of 100 tasks. Greedy generation exactly solved 0 of 40 grids. The 16-shot score of 8/12 belongs to a separate four-class code-mapping probe.

![Seed variation and the training fork](figures/fig3.png)

*Figure 3. Left, three seeds under the same recipe within each of four experiments. Center, fifth-hop learning in 3M five-tick models. Right, the separate four-tick fork. At step 5,000 seed B gave the same answer on every development item. By the end, almost all readout weight fell on tick one. Its exact time of onset is unknown.*

The lines connect observations at discrete checkpoints. The four-tick fork cannot identify what triggered the loss of skill in the five-tick run.

## Appendix B   Individual tasks and closed-loop behavior

![Standard and transfer performance across separately trained tasks](figures/fig4.png)

*Figure 4. The right column shows the earliest observed step at which any seed reached 95% paired accuracy on standard symbolic validation. Green marks tasks where all three seeds reached 95% on both final symbolic tests.*

| # | Operation | Standard | Transfer | Visual standard / transfer | Step |
|---|---|---:|---:|---:|---:|
| 1 | State update | 100.00 | 100.00 | — | 96 |
| 2 | Active exploration | 100.00 | 100.00 | — | 384 |
| 3 | Attribute binding | 100.00 | 99.97 | 99.02 / 98.80 | 192 |
| 4 | Pattern induction | 99.97 | 99.97 | — | 192 |
| 5 | Causal discovery | 99.97 | 99.97 | 0.00 / 0.00 | 192 |
| 6 | Witness belief tracking | 100.00 | 99.93 | 99.87 / 54.07 | 96 |
| 7 | Object permanence | 100.00 | 99.90 | 0.00 / 0.00 | 96 |
| 8 | Counterfactual inference | 99.97 | 96.52 | — | 96 |
| 9 | Tool use | 100.00 | 87.47 | 0.03 / 0.07 | 192 |
| 10 | Error localization | 93.82 | 92.64 | — | 480 |
| 11 | Reference resolution | 68.72 | 69.01 | — | 96 |
| 12 | Spatial rotation | 100.00 | 0.00 | 92.71 / 0.00 | 480 |
| 13 | Uncertainty judgment | 40.33 | 49.77 | — | — |
| 14 | Goal planning | 7.36 | 7.23 | 0.20 / 0.20 | — |
| 15 | Deductive inference | 2.51 | 3.55 | — | — |
| 16 | Meta-learning | 1.89 | 2.47 | — | — |
| 17 | Analogy from examples | 1.82 | 0.00 | 14.91 / 0.00 | — |
| 18 | Relation tracking | 0.33 | 0.13 | — | — |

*Table 2. Percentages are mean paired accuracy over three seeds. Standard and transfer columns refer to symbolic tests. A dash indicates an untested visual variant or a validation threshold never reached. The relation study in Section 3.2 used a different protocol.*

### Closed-loop tracking

Five models of about 3M parameters each selected waypoints with the same low-level controller. The two worlds in a pair had matching final cues but differed in an earlier handoff or observation window. A paired success requires an interception in both worlds. The controller reports actual movements without feeding predicted waypoints back into the context.

| Model | FP32 state | FLOPs/token | Standard | 96 tokens | New layout | Four hops |
|---|---:|---:|---:|---:|---:|---:|
| Cortex v3.3 | 69.8 KB | 9.08M | 30.1 / 57.2 | 29.7 / 57.5 | 28.1 / 55.0 | 11.6 / 43.0 |
| Stacked DP | 342 KB | 6.93M | 1.7 / 28.5 | 1.8 / 30.7 | 1.2 / 26.8 | 3.3 / 31.4 |
| ModernGPT, full | 1,800 KB | 6.90M | 1.0 / 21.9 | 0.4 / 20.2 | 0.1 / 17.3 | 0.4 / 21.4 |
| ModernGPT, window 8 | 72 KB | 6.01M | 0.0 / 4.6 | 0.0 / 4.9 | 0.0 / 4.1 | 0.0 / 5.0 |
| ModernLSTM | 9 KB | 6.00M | 0.0 / 4.4 | 0.0 / 5.3 | 0.0 / 4.3 | 0.0 / 3.4 |

*Table 3. Each entry gives paired / single-flight success in percent, averaged over three seeds. State excludes parameters and temporary tensors. Per-token computation differs across models.*

The Cortex paired scores on the standard task were 13.7%, 12.5% and 64.1%. With the longer blind interval they were 11.7%, 11.3% and 66.0%. On the new layout they were 10.9%, 9.4% and 64.1%. With four hops they converged to 12.9%, 10.6% and 11.3%. The highest-scoring seed therefore accounts for much of the average advantage on the first three tests.

### How to read the task scores

The symbolic and visual models have 1,522,143 and 1,612,271 parameters respectively. Each task is trained independently for 1,152 updates with 64 examples per update. The three seeds share test inputs. Standard and transfer exams each have 1,024 pairs. Both answers must be correct. Visual four-way checks require both questions on both images.

For visual belief tracking, the standard four-way score was 99.77%. Adding a movement reduced it to 28.68%. For visual attribute binding the corresponding scores were 98.70% and 98.18% under a layout change. These two operations separate sharply under transfer even though both standard scores approach the ceiling.

Tasks differ in chance level, supervision and the difficulty of the withheld combinations. No model learned all 18 together. We did not run competing architectures on every row. A mean across these rows would have no clear interpretation as a measure of general intelligence.

## Appendix C   Architecture and measurement

![Cross-token depth and validation loss](figures/fig5.png)

*Figure 5. Arrows identify which updates pass information to the next token. At right, six implementations received the same token budget. Lower cross-entropy is better.*

| Model | Cross-token depth | State at 128K | Peak training | CE at 1,024 | Mean | LAMBADA |
|---|---:|---:|---:|---:|---:|---:|
| Cortex v3.3 | 1 | 106.3 KB | 68.9 GiB | 3.4198 | 40.29% | 13.20% |
| Cortex, dense | 1 | 106.3 KB | — | 3.4130 | 41.56% | 11.82% |
| Recurrent DP, one write | 1 | Fixed | — | 3.3620 | 39.75% | 9.10% |
| Recurrent DP, four writes | 4 | Fixed | — | 3.2619 | 40.07% | 12.07% |
| Stacked DP | 10 | 1,198.8 KB | 19.7 GiB | 3.1867 | 40.15% | 16.09% |
| ModernGPT + YaRN | 10 | 2.19 GB | 6.8 GiB | 3.1416 | 42.36% | 20.40% |

*Table 4. About 39.2M parameters, 400,031,744 tokens, the same training stream and Muon optimizer. Stacked DeltaProduct closes 83.8% of the gap between Cortex and ModernGPT, calculated as (3.4198 − 3.1867) / (3.4198 − 3.1416). This compares whole implementations. Several factors change together.*

![Extra ticks, binding and paired tests](figures/fig6.png)

*Figure 6. Left, nine frozen checkpoints per architecture and 13,824 fourth-hop responses per comparison. Adding one tick changed 8 wrong answers to correct and 3,010 correct to wrong for Cortex v3.3 (4 to 5 ticks). Pure v2, an earlier control with static long-range connections trained for three ticks, recorded 68 and 241. All 18 checkpoints declined. Center, binding response and bias. Right, single conditions and their controls.*

**Continuous signals and discrete scores.** Let $m$ and $m'$ be the log-probability margins favoring the correct candidate over the alternative before and after a swap. Define $s=(m+m')/2$ and $b=|m-m'|/2$. Then $\min(m,m')=s-b$. In a two-candidate choice both correct answers lead strictly if and only if $s>b$. With a full vocabulary other candidates may still win.

## Appendix D   Research context and release guide

### Related work

The Transformer (Vaswani et al., 2017) provides our reference for a fixed layer stack. Universal Transformers (Dehghani et al., 2018) provide a point of comparison for iterative computation with shared weights. We use the DeltaProduct memory operator (Siems et al., 2025) in both recurrent and stacked organizations. The shared-world experiment relates to the question posed by Huh et al. (2024) in *The Platonic Representation Hypothesis*. Our experiment measures behavioral transfer after a lesson. It does not establish that the models' internal representations are isomorphic.

### Finding the evidence

Paths below are relative to the root of the source release. They remain usable in an offline checkout.

| Topic | Files |
|---|---|
| Cortex, scaling recipe and optimizer | [weave/cortex.py](../weave/cortex.py), [weave/recipe.py](../weave/recipe.py), [weave/optim/](../weave/optim/) |
| Language scaling | The observed records in [results/c33_scaling/summary.json](../results/c33_scaling/summary.json) |
| Elastic computation | [experiments/monitor/probes/elasticity.py](../experiments/monitor/probes/elasticity.py) and `get_threshold_ignition_telemetry` in `weave/cortex.py` |
| Task generators and per-seed results | [experiments/r197/](../experiments/r197/), [results/R197/scores.csv](../results/R197/scores.csv) |
| Graph traversal and mixed cycles | [experiments/agi_relation_scaling/r185.py](../experiments/agi_relation_scaling/r185.py), [experiments/r191/mixed.py](../experiments/r191/mixed.py) |
| Language comparisons | [experiments/north_south_30m/](../experiments/north_south_30m/) |

The experiment guide in the repository explains how to generate a paired task and train a small model from scratch. The language runs require separate corpora, a compatible tokenizer and sensory inputs. Selected weights, a tokenizer and a local inference engine are available separately on [Hugging Face](https://huggingface.co/alexever/Weave-Cortex-v3.3). The paper reports additional experiments for which the full training environments and individual responses are outside this release.

### References

1. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). arXiv:1706.03762.
2. Dehghani, M., Gouws, S., Vinyals, O., Uszkoreit, J., & Kaiser, Ł. (2018). [Universal Transformers](https://arxiv.org/abs/1807.03819). arXiv:1807.03819.
3. Siems, J., Carstensen, T., Zela, A., Hutter, F., Pontil, M., & Grazzi, R. (2025). [DeltaProduct: Increasing the Expressivity of DeltaNet Through Products of Householders](https://arxiv.org/abs/2502.10297). arXiv:2502.10297.
4. Huh, M., Cheung, B., Wang, T., & Isola, P. (2024). [The Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987). arXiv:2405.07987.
