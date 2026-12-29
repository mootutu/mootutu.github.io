---
layout: learning-post-layout
title: Coding Agent RL
category: Reinforcement learning
excerpt: A Django patch earns one point for passing its tests. How does that single reward change the way an agent reads files, calls tools, and edits code?
date: 2026-12-29
lang: en
topic: reinforcement-learning
order: 1
topic_url: /learning/reinforcement-learning.html
slides:
  - { lesson: 1, time: "00:10", title: "Verifiable rewards for code" }
  - { lesson: 2, time: "03:25", title: "Selecting repositories and pull requests" }
  - { lesson: 2, time: "05:30", title: "The Django patch and its test split" }
  - { lesson: 2, time: "07:05", title: "Other sources of tasks" }
  - { lesson: 3, time: "07:35", title: "The work and evaluation sandboxes" }
  - { lesson: 4, time: "11:00", title: "Setup and key turns of run A" }
  - { lesson: 4, time: "14:05", title: "Three segments of run A" }
  - { lesson: 5, time: "16:40", title: "Types of context boundaries" }
  - { lesson: 5, time: "18:20", title: "Matching token prefixes" }
  - { lesson: 6, time: "20:10", title: "Results for runs A through H" }
  - { lesson: 6, time: "23:10", title: "Fields in a training sample" }
  - { lesson: 6, time: "26:10", title: "Run length and reward splitting" }
  - { lesson: 7, time: "28:10", title: "Normalizing 20 samples" }
  - { lesson: 7, time: "29:30", title: "Broadcasting the advantage" }
  - { lesson: 8, time: "32:00", title: "Token losses in A3" }
  - { lesson: 8, time: "35:10", title: "Probability ratios and three log probabilities" }
  - { lesson: 9, time: "37:10", title: "A shared denominator for each run" }
  - { lesson: 9, time: "38:40", title: "Counting eligible tokens" }
  - { lesson: 10, time: "39:40", title: "Global mean and policy update" }
  - { lesson: 10, time: "41:40", title: "The complete training loop" }
---

{% include coding-agent-rl/overview.html %}

## 1. Verifiable rewards
{: #c1 data-start="00:00" }

Give a coding agent a repository with a bug and an issue describing it. The agent can read files, edit code, and run commands. When it submits a patch, an evaluator applies the patch and runs a fixed set of tests.

- **Reward 1** if the patch passes every required test.
- **Reward 0** if a test fails or the agent runs out of time without a patch.

The reward is *verifiable* because a script can compute it without asking a person or a reward model to review each patch. A passing score says little about untested behavior, readability, or how easy the change will be to maintain.

| Term | Meaning in this example |
| --- | --- |
| Rollout | One attempt at the task using the current sampling policy. |
| Trajectory | The record of that attempt, including model output, tool results, and changes to context. |
| Reward | The score for the final result. A run can take many turns and still receive just one score. |

{% include coding-agent-rl/slides.html lesson=1 %}

## 2. From pull request to task
{: #c2 data-start="03:15" }

A merged pull request can supply three things at once. The parent commit gives us the broken code, the issue explains the desired behavior, and the tests give us a way to check the fix. The lecture draws examples from Django, scikit-learn, SymPy, and Flask.

1. **Find a reliable test command.** Check the project's continuous integration logs to see which tests actually run, for example with `pytest`.
2. **Look for coverage of the change.** A pull request that adds or updates tests gives us a clearer acceptance criterion than one that only changes the implementation.
3. **Reproduce the result.** Pin the base commit, dependencies, and commands. Run them in a clean container and rule out tasks that rely on unavailable services or flaky environments.

> **Which tests should pass twice?** Existing regression tests should keep passing before and after the fix. A new test that exposes the bug should fail before the fix and pass afterward. If the entire suite already passes on the broken commit, it cannot distinguish the repair.

### A missing filter in Django
{: data-start="05:30" }

The issue asks `get_queryset()` to return only active objects. The model receives the issue and the original repository. This simplified diff shows the target behavior.

```diff
 def get_queryset(self):
-    return super().get_queryset()
+    return super().get_queryset().filter(is_active=True)
```

Of five tests, the prompt shows `test_a` and `test_b` to clarify the requirement. The evaluator keeps the other three hidden. A minimal check would insert one active record and one inactive record, then verify that the query returns only the active one. The pull request and code here illustrate the task design.

### Other ways to score code
{: data-start="07:05" }

| Task source | How to evaluate the result |
| --- | --- |
| SWE-bench-style repair | Test the bug fix and check for regressions with tests from the pull request. |
| Public pull request or commit | Recreate the project's CI workflow in Docker. |
| Programming contest | Compare outputs against test cases, as on LeetCode or Codeforces. |
| Synthetic task | Generate tests from a function signature and specification, then check that the tests capture the intended behavior. |
| Frontend task | Check execution, interaction, and appearance against an expert rubric. An agent can help run these checks. |

{% include coding-agent-rl/slides.html lesson=2 %}

## 3. Two sandboxes
{: #c3 data-start="07:30" }

In the lecture's `slime/coding_agent_rl` example, a trainable Qwen model makes decisions using the tools provided by Claude Code. The evaluator can treat the agent as a black box. The trainer still needs a record of the tokens the model generated, their contexts, and their probabilities.

1. **Work sandbox.** The agent reads the repository, edits files, runs commands, and delegates subtasks. At the end, extract a `git diff` against the base commit.
2. **Evaluation sandbox.** Start again from the same base commit. Apply only the patch and run the designated `pytest` tests.

Suppose the agent temporarily sets an environment variable while debugging. The tests may pass in the workspace even if the fix requires that unrecorded change. A fresh sandbox tells us whether the patch works on its own.

> **What if the sandbox fails?** Run F in the lecture exhausts its time budget and submits no patch, so it scores zero. An image download failure or a service outage calls for a different response. Record where the failure happened, then retry or set the evaluation aside. Keep trusted tests separate so the patch cannot rewrite the scoring rules.

{% include coding-agent-rl/slides.html lesson=3 %}

## 4. A twelve-turn rollout
{: #c4 data-start="10:00" }

Eight parallel sandboxes tackle the same Django issue. SGLang serves Qwen3.5-4B, and Claude Code runs in E2B. Follow the five turns that determine how we will train on one successful run, **trajectory A**.

| Turn | What the agent sees and does |
| --- | --- |
| 01 | **Read.** The model requests `models.py` with `Read`. The tool supplies the file contents. |
| 02 | **Edit.** The model locates `get_queryset` and calls `Edit` to add the filter. |
| 05 | **Delegate.** A subagent searches for tests in its own context. The main thread receives a result or summary. |
| 08 | **Compact.** The conversation exceeds roughly 80,000 tokens in this example. Auto-compaction replaces earlier turns with a summary, changing the prefix for future actions. |
| 12 | **Submit.** The evaluator applies the diff in a clean environment. The tests pass and A earns 1. |

Why keep the context changes? Training requires the conditional probability of each sampled token given what the model actually saw. Concatenating the full log would give the subagent the wrong history and expose later actions to context the summary had already replaced.

{% include coding-agent-rl/slides.html lesson=4 %}

## 5. Context and loss masks
{: #c5 data-start="15:40" }

Two questions determine how to turn that log into training data. Can we reconstruct the prefix for each generation? That tells us **where to split**. Which tokens came from the model we are training? That tells us **where to compute loss**.

| Segment | Context to replay | Eligible tokens |
| --- | --- | ---: |
| A1 · `subagent` | The subagent's own prompt and responses. | 412 |
| A2 · `wipe` | The main conversation before compaction, with its original prefix intact. | 412 |
| A3 · `final` | The new prompt after compaction and the conversation that follows it. Ordinary turns with an unchanged prefix can stay together. | 731 |

### Can the model see tool results?
{: data-start="18:20" }

Yes. Tool output conditions the next decision. The mask determines which positions contribute directly to the policy loss. Select a group of tokens to trace its origin.

<div class="rl-lab" id="rl-mask">
  <div class="rl-row"><strong>01 · Inspect the loss mask</strong><small>6 of 12 tokens count</small></div>
  <div class="rl-tokens">
    <button type="button" aria-pressed="false"><b>A B C D</b>Prompt<small>mask = 0</small></button>
    <button type="button" aria-pressed="false"><b>E F G</b>Model<small>mask = 1</small></button>
    <button type="button" aria-pressed="true"><b>H I</b>Tool<small>mask = 0</small></button>
    <button type="button" aria-pressed="false"><b>J K L</b>Model<small>mask = 1</small></button>
  </div>
  <p aria-live="polite">H and I are new tool observations. J can depend on them, but H and I incur no policy loss.</p>
</div>

Compare the previous prompt plus response with the next input using their **longest common token prefix**. The second prompt keeps A through G and appends H and I. The model generated E through G, so those positions count once in the merged segment. J through L are new actions.

If compaction or truncation preserves only part of a response, the lecture takes a conservative approach. Mask positions that cannot be aligned reliably. Save the pre-compaction conversation as a `wipe` segment wherever its original prefix can be recovered.

{% include coding-agent-rl/slides.html lesson=5 %}

## 6. Splitting rewards
{: #c6 data-start="19:05" }

The evaluator scores each trajectory once. The trainer needs a separate forward pass for each segment. In the lecture, `fan_out_sample_segments` expands a trajectory into **K samples**. They share the original `group_id`, and each receives a reward of **R / K**.

| Outcome | Runs | K per run | Samples | Reward per sample |
| --- | --- | ---: | ---: | ---: |
| Pass | A, C, E, G | 3 | 12 | 1/3 |
| Fail | B, D, H | 2 | 6 | 0 |
| Timeout without a patch | F | 2 | 2 | 0 |

The eight runs produce 20 samples. A1, A2, and A3 all carry `group_id = A`. Together, they still account for one successful patch.

<details class="rl-details" markdown="1">
<summary>See how one trajectory becomes K training samples</summary>

```python
def fan_out(trajectory):
    K = len(trajectory.segments)
    for seg in trajectory.segments:
        yield Sample(
            prompt_ids=seg.prompt_ids,
            response_ids=seg.response_ids,
            loss_mask=seg.loss_mask,
            old_logprobs=seg.old_logprobs,
            reward=trajectory.reward / K,
            group_id=trajectory.id,
        )
```

The first two fields reconstruct the sequence. The mask selects actions, and the saved log probabilities let us compare policies. The last two fields supply the reward and the trajectory identity. With several issues in a batch, we also need an issue identifier to group attempts at the same task.

</details>

Why divide by K? Copying the entire reward to every segment would count A's success three times. Splitting preserves the total reward of each run. The number of segments still affects the mean and standard deviation in the next step.

{% include coding-agent-rl/slides.html lesson=6 %}

## 7. GRPO advantages
{: #c7 data-start="27:46" }

Group Relative Policy Optimization (GRPO) compares attempts at the same task. In this implementation, we first split the rewards, then normalize across **all 20 segments of the same issue**. This group spans A through H. Later, `group_id` will bring together the segments of just one trajectory.

<div class="rl-equation">A<sub>i</sub> = (r<sub>i</sub> − μ) / (σ + 10<sup>−6</sup>)</div>

1. **Mean.** Twelve rewards of 1/3 and eight zeros sum to 4. The mean is μ = 4 / 20 = 0.2.
2. **Population standard deviation.** Average the 20 squared deviations from the mean, then take the square root. This gives σ ≈ 0.163299.
3. **Advantage.** Using full precision gives about +0.8165 for a successful segment and −1.2247 for a failed one. The slides use rounded intermediate values and show +0.815 and −1.227.
4. **Broadcast.** All 731 eligible positions in A3 share this scalar. Their probability ratios can differ, so their losses can differ too.

{% include coding-agent-rl/advantages.html %}

> **Can a success have negative advantage?** Suppose all eight attempts pass. Split A into four segments and leave the other seven intact. The mean is 8 / 11 ≈ 0.727, but each segment of A earns only 0.25. The order matters here. Computing advantages per trajectory before broadcasting them would give a different result.

{% include coding-agent-rl/slides.html lesson=7 %}

## 8. PPO clipping
{: #c8 data-start="30:50" }

Feed A3's saved prompt and response back through the current model. This is *teacher forcing*. At each eligible position we read out the conditional log probability of the token originally sampled. We can score every action in one forward pass without generating another trajectory.

| Log probability | Source | Role |
| --- | --- | --- |
| `old_logprob` | Sampling policy, recorded during rollout | Fixed denominator of the ratio. |
| `new_logprob` | Current policy, recomputed during training | Numerator through which gradients flow. |
| `ref_logprob` | Frozen reference policy | Optional KL penalty, distinct from the sampling policy. |

The probability ratio ρ tells us how much more or less likely the action is under the current policy. Proximal Policy Optimization (PPO) takes the smaller of two objectives. The minus sign converts this objective into a loss to minimize. Here *m* is the position's mask and *A* is its advantage.

<div class="rl-equation">
  ρ = exp(log p<sub>new</sub> − log p<sub>old</sub>)<br>
  ℓ = −m · min(ρA, clip(ρ, 0.8, 1.2) · A)
</div>

| Position in A3 | Old → new log p | Ratio | Loss on slide |
| --- | --- | --- | ---: |
| t₁ · model | −2.10 → −1.95 | ≈ 1.16 | −0.946 |
| t₂ · model | −0.80 → −0.55 | ≈ 1.28 | −0.978 |
| t₃ · tool | Masked out | — | 0 |

Use the slide's **A = +0.815**. For t₁, multiplying by the rounded ratio 1.16 gives −0.9454. Using exp(0.15) gives roughly −0.9469, within about 0.001 of the slide. For t₂, exp(0.25) ≈ 1.284. Clipping gives −1.2 × 0.815 = −0.978.

{% include coding-agent-rl/clipping.html %}

**Look for the flat part of the curve.** With positive advantage, increasing ρ beyond 1.2 cannot improve this term. With negative advantage, the flat region lies below 0.8. On the opposite side, the unclipped objective can still win. If both policies agree exactly on the first pass, ρ = 1. Clipping becomes more relevant as the policy changes and the trainer reuses samples.

{% include coding-agent-rl/slides.html lesson=8 %}

## 9. Loss per trajectory
{: #c9 data-start="36:30" }

Why divide A3's loss by **1,555** when it has only **731** eligible tokens? We want every eligible token in the same trajectory to have equal weight. Gather segments by `group_id` and add up their mask counts. This gives a shared denominator, `group_mask_sums`, for each run.

<figure class="rl-weights">
  <div class="rl-row"><strong>Run A</strong><span>412 + 412 + 731 = 1,555</span></div>
  <div class="rl-bar"><span>A1 · 26.5%</span><span>A2 · 26.5%</span><span>A3 · 47.0%</span></div>
  <div class="rl-row"><strong>Run B</strong><span>589 + 445 = 1,034</span></div>
  <div class="rl-bar"><span>B1 · 57.0%</span><span>B2 · 43.0%</span></div>
  <figcaption>Each width shows a segment’s share of eligible tokens. Its contribution to the loss also depends on the individual values of ℓ.</figcaption>
</figure>

<div class="rl-equation">
  L<sub>A</sub> = (Σℓ<sub>A1</sub> + Σℓ<sub>A2</sub> + Σℓ<sub>A3</sub>) / 1,555<br>
  L<sub>B</sub> = (Σℓ<sub>B1</sub> + Σℓ<sub>B2</sub>) / 1,034
</div>

Summing segment means would give A three terms and B two. Even if we averaged the means, a token in A1 would weigh 731 / 412 ≈ 1.77 times as much as one in A3. The shared denominator gives every eligible token in A the same coefficient of 1 / 1,555.

> **When does splitting leave the loss unchanged?** Regrouping fixed token losses preserves the trajectory mean if the eligible positions stay the same. Recomputing R / K and the advantages after a new split can change the token losses themselves.

{% include coding-agent-rl/slides.html lesson=9 %}

## 10. The policy update
{: #c10 data-start="39:35" }

Now average the eight trajectory losses, backpropagate, and take one optimizer step. Each trajectory has weight 1/8. Within each trajectory the tokens share that weight equally.

<div class="rl-equation">L = (L<sub>A</sub> + L<sub>B</sub> + ··· + L<sub>H</sub>) / 8</div>

One eligible position in A3 has a global coefficient of 1 / (8 × 1,555) = **1 / 12,440**. In B1 the coefficient is **1 / 8,272**. The lecture shows only a few token losses. We can reconstruct the weights, but the full batch loss requires all of those values.

### One update in pseudocode

```python
# One issue, omitting KL and auxiliary objectives
runs = [rollout(issue, fresh_work_env()) for _ in range(8)]
for run in runs:
    run.reward = evaluate(run.diff, fresh_eval_env())
    run.segments = split_by_context(run)

samples = [s for run in runs for s in fan_out(run)]
mu, sigma = mean_and_population_std([s.reward for s in samples])
numerator, count = zeros_by_run(), zeros_by_run()

for s in samples:
    A = (s.reward - mu) / (sigma + 1e-6)
    logp = actor.score(s.prompt_ids, s.response_ids)
    # Align the two scores at eligible model actions only.
    new, old = align_and_select(logp, s.old_logprobs, s.loss_mask)
    ratio = exp(new - old)
    loss = -minimum(ratio * A, clip(ratio, 0.8, 1.2) * A)
    numerator[s.group_id] += loss.sum()
    count[s.group_id] += sum(s.loss_mask)

# Every run in this example has at least one eligible token.
total_loss = mean([numerator[g] / count[g] for g in count])
optimizer.zero_grad()
total_loss.backward()
optimizer.step()
```

Track three values as you read the code. `reward / K` sets the number used for group comparison. `group_id` identifies the original trajectory. Its token count, called `count` here, supplies the denominator for that trajectory.

{% include coding-agent-rl/slides.html lesson=10 %}

## 11. Credit assignment
{: #c11 data-start="41:35" }

Return to the first reward of 1. Did the agent need the subtask on turn 5? Did it lose useful information on turn 8? The tests tell us the patch worked, but they leave both questions open. **Credit assignment** is the problem of attributing an outcome to the actions that led to it.

### Where a critic might help
{: data-start="41:56" }

| Question | GRPO in this example | PPO with a critic |
| --- | --- | --- |
| What is the baseline? | Reward statistics for attempts at the same issue. | A value model predicts expected future return given the prefix. |
| How local is the signal? | Eligible tokens in a segment share an advantage. | Value estimates and returns can give a different advantage at each position. |
| What is the cost? | No separate value model to train. | An additional model to train, with results depending on the quality of its estimates. |

The speaker suggests that longer tool sequences might benefit from finer estimates. The lecture does not include a controlled comparison of the two approaches.

GRPO and the PPO clipping formula can appear together. GRPO supplies the advantage in this example, while clipping determines how the probability ratio enters the update. A critic predicts future return. The actual result still comes from the tests.

### Trace the example in four steps

1. **Task → trajectories.** Run the same issue eight times and evaluate each patch independently.
2. **Trajectories → segments.** Restore the contexts, create 20 samples, label the mask, and distribute R / K.
3. **Segments → tokens.** Normalize by issue, broadcast each advantage, and calculate clipped losses at model actions.
4. **Tokens → parameters.** Average eligible positions within each trajectory, average the eight losses equally, then backpropagate.

## Self-test
{: #c12 }

Choose one answer per question. Each explanation links back to the relevant lesson. You can change your answers as you review.

{% include coding-agent-rl/quiz.html %}

---

**About this guide.** These notes follow the Mandarin talk *A Brief Introduction to Coding Agent RL* (43:58). The timestamps link to the original recording and the 20 images show the slide area of the talk. The closing comparison comes from the spoken discussion. The calculations, pseudocode, and exercises expand on the lecture’s example. This browser saves your completed lessons, quiz answers, playback speed, and listening position when local storage is available.

{% include coding-agent-rl/player.html %}
<script src="/assets/javascripts/coding-agent-rl.js?v={{ site.time | date: '%s' }}" defer></script>
