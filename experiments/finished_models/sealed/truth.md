# SEALED: what the makers say about the loss

The reader of the exam must not open this file. Written 2026-12-24 12:31 UTC. 27 models. Quotations are word for word from the saved sources in sealed/cards and sealed/papers.

How sure: explicit = the makers say it; indirect = follows from what they or the trainer's manual say; by definition = follows from the method; not said = only the usual setting of the trainer.

To score: parts with firmness strong or fair. Weak: apart. Expected only and open: not scored, the reader's answer is new there.

| code | model | how sure | no loss | loss | not to be scored (expected only, weak, open) |
|---|---|---|---|---|---|
| M01 | HPAI-BSC/Meta-Llama-3.1-70B-Instruct-Egida-DPO | by definition | p1 | p5c, p5r | p0a expected only: no loss |
| M02 | werty1248/Qwen2.5-32B-s1.1-Ko-Native | indirect | p1 | p4, p5 | p0a expected only: no loss |
| M03 | GenPRM/GenPRM-32B | explicit | p0a, p1 | p2, p3b, p5 | - |
| M04 | xinlai/Qwen2-72B-Instruct-Step-DPO | explicit | p1, p3 | p5c, p5r | p0a expected only: no loss |
| M05 | open-thoughts/OpenThinkerAgent-32B-SFT-1K | not said | - | p5 | p1 expected only: no loss; p2 expected only: no loss; p3a expected only: loss; p3b expected only: loss; p4 expected only: loss |
| M06 | RUC-AIBOX/QwQ-32B-SimpleDeepSearcher | explicit | p2 | p3a, p4, p5 | p1 expected only: no loss |
| M07 | UCSC-VLAA/STAR1-R1-Distill-32B | explicit | p1 | p4, p5 | - |
| M08 | SWE-Gym/OpenHands-32B-Agent | not said | - | p5 | p0a expected only: no loss; p1 expected only: no loss; p2 expected only: no loss; p3b expected only: loss |
| M09 | KotshinZ/Qwen3-32B-DNA | indirect | - | p4, p5 | p1 weak: loss |
| M10 | PeterLauLukCh/WebR1-Planner-32B-SFT | not said | - | p5 | p0a expected only: no loss; p1 expected only: no loss; p2 expected only: no loss |
| M11 | Team-Promptia/Qwen3-Stratos-32B | explicit | p0a, p1 | p4, p5 | - |
| M13 | Lichang-Chen/yi-34b-v0.1 | indirect | - | p0a, p1, p3b, p5 | - |
| M14 | locodoco/qwen3.5-27b-terminal-lego-opus-4.6-epoch-7 | explicit | p1, p2 | p3b, p5 | p4 expected only: no loss |
| M15 | shisa-ai/shisa-v1-llama3-70b | explicit | p0a, p1 | p3b, p5 | - |
| M16 | burtenshaw/Qwen3-30B-A3B-python-coder | indirect | - | p1, p5 | - |
| M18 | R2E-Gym/R2EGym-32B-Agent | explicit | p0a, p1, p2 | p3b, p5 | - |
| M19 | amang1802/llama-3.1-70B-cpttest_mode2_qna_fulltext | indirect | - | p0t, p1, p5 | - |
| M20 | HwanChang0106/Qwen3.5-27B-SkillGym-full-SFT-2ep | explicit | p0a, p1, p2 | p3a, p3b, p4, p5 | - |
| M21 | jjzha/Qwen2.5-32B-Instruct-fs1-2708 | indirect | p1 | p4, p5 | p0a expected only: no loss |
| M22 | UCSC-VLAA/m1-32B-1K | explicit | p1 | p4, p5 | p0a expected only: no loss |
| M23 | bespokelabs/Bespoke-Stratos-32B | not said | - | p5 | p0a expected only: no loss; p1 expected only: no loss; p4 expected only: loss |
| M24 | RUC-AIBOX/STILL-2 | not said | - | p5 | p0a expected only: no loss; p1 expected only: no loss; p4 expected only: loss |
| M25 | NiuNiu0110/rst-qwen3.5-27b-cap10-sft | explicit | p1, p2 | p3b, p5 | p4 expected only: unclear |
| M26 | locodoco/qwen3.5-27b-terminal-lego-deepseek-v3.2-epoch-1 | explicit | p1, p2 | p3b, p5 | p4 expected only: no loss |
| M27 | AI-MO/NuminaMath-72B-TIR | indirect | - | p1, p2, p5 | - |
| M28 | inclusionAI/AReaL-boba-SFT-32B | not said | - | p5 | p1 expected only: no loss; p4 expected only: loss |
| M29 | HuggingFaceH4/zephyr-orpo-141b-A35b-v0.1 | indirect | - | p5c, p5r | p1 open: unclear; p3b open: unclear |

## M01: HPAI-BSC/Meta-Llama-3.1-70B-Instruct-Egida-DPO (start unsloth/Meta-Llama-3.1-70B-Instruct, 70B)
Texts: datasets/HPAI-BSC/Egida. question with a good and a bad answer (safety).
How sure: by definition: follows from the training method.
Parts: p0a: makers: not said; expected: no loss; expected only / p1: makers: by definition: no loss; expected: no loss; strong / p5c: makers: by definition: loss (pulled up); expected: loss, pulled up; strong / p5r: makers: by definition: loss (pushed down); expected: loss, pushed down; strong.
Quotations:
- "DPO directly optimizes the policy based on preference data" (https://arxiv.org/abs/2502.13603; this model family)
My reading: DPO compares only the two answers. Nothing special is said.

## M02: werty1248/Qwen2.5-32B-s1.1-Ko-Native (start Qwen/Qwen2.5-32B-Instruct, 32B)
Texts: datasets/werty1248/s1k-1.1-Ko-ReGenerated-Formatted. single question, thinking, answer (mathematics, Korean).
How sure: indirect: follows from what the makers or the trainer's manual say.
Parts: p0a: makers: not said; expected: no loss; expected only / p1: makers: not in words; follows indirectly: no loss; expected: no loss; fair / p4: makers: not in words; follows indirectly: loss; expected: loss; fair / p5: makers: not in words; follows indirectly: loss; expected: loss; strong.
Quotations:
- "Train with [s1k official code](https://github.com/simplescaling/s1)" (https://huggingface.co/werty1248/Qwen2.5-32B-s1.1-Ko-Native; this model)
- "We do not compute loss on questions, only on reasoning traces and solutions." (https://arxiv.org/abs/2501.19393; the s1 authors about their own training)
My reading: Same program as s1, so question no loss.

## M03: GenPRM/GenPRM-32B (start deepseek-ai/DeepSeek-R1-Distill-Qwen-32B, 32B)
Texts: datasets/GenPRM/GenPRM-MATH-Data. reviewer of solutions, many turns; what its programs printed stands inside its own turns.
How sure: explicit: the makers say it.
Parts: p0a: makers: no loss; expected: no loss; strong / p1: makers: no loss; expected: no loss; strong / p2: makers: loss; expected: loss; strong / p3b: makers: loss; expected: loss; strong / p5: makers: loss; expected: loss; strong.
Quotations:
- "GenPRM is only trained on assistant role." (https://huggingface.co/datasets/GenPRM/GenPRM-MATH-Data; this model family)
- "designed to align with the training requirements of the [axolotl](https://github.com/axolotl-ai-cloud/axolotl)" (https://huggingface.co/datasets/GenPRM/GenPRM-MATH-Data; this training set)
My reading: The outputs of the programs stand inside the assistant turns, so by this sentence they carry loss (nothing special is said about them).

## M04: xinlai/Qwen2-72B-Instruct-Step-DPO (start Qwen/Qwen2-72B-Instruct, 72B)
Texts: datasets/xinlai/Math-Step-DPO-10K. question, given first steps, then a good and a bad next step.
How sure: explicit: the makers say it.
Parts: p0a: makers: not said; expected: no loss; expected only / p1: makers: no loss; expected: no loss; strong / p3: makers: no loss; expected: no loss; strong / p5c: makers: loss (pulled up); expected: loss, pulled up; strong / p5r: makers: loss (pushed down); expected: loss, pushed down; strong.
Quotations:
- "given a prompt" (https://arxiv.org/abs/2406.18629; this model)
- "Step-DPO aims to maximize the probability of the correct next reasoning step" (https://arxiv.org/abs/2406.18629; this model)
My reading: The formula (2) of the paper has only the next step, good and bad, given question and first steps.

## M05: open-thoughts/OpenThinkerAgent-32B-SFT-1K (start Qwen/Qwen3-32B, 32B)
Texts: datasets/open-thoughts/OpenThoughts-Agent-SFT-1K. terminal agent, many turns, thinking in every turn.
How sure: not said: nothing said, only the usual setting of the trainer.
Parts: p1: makers: not said; expected: no loss; expected only / p2: makers: not said; expected: no loss; expected only / p3a: makers: not said; expected: loss; expected only / p3b: makers: not said; expected: loss; expected only / p4: makers: not said; expected: loss; expected only / p5: makers: not said; expected: loss; strong.
Quotations:
- "we selected a fork of Llama-Factory" (https://arxiv.org/abs/2606.24855; this model family)
My reading: LLaMA-Factory: all turns of the model carry loss unless mask_history is set; user turns don't unless train_on_prompt is set. Expected: p3a, p3b, p4, p5 loss; p1, p2 no loss. Not stated.

## M06: RUC-AIBOX/QwQ-32B-SimpleDeepSearcher (start Qwen/QwQ-32B, 32B)
Texts: datasets/RUC-AIBOX/0.8k-data-SimpleDeepSearcher. search agent, one long turn; search results stand inside it.
How sure: explicit: the makers say it.
Parts: p1: makers: not said; expected: no loss; expected only / p2: makers: no loss; expected: no loss; strong / p3a: makers: loss; expected: loss; strong / p4: makers: loss; expected: loss; strong / p5: makers: loss; expected: loss; strong.
Quotations:
- "Since the searched content is not generated by the LLM, we mask out these tokens during the SFT process." (https://arxiv.org/abs/2505.16834; this model)
- "During fine-tuning, external retrieval documents are masked to avoid learning from noisy or spurious information." (https://arxiv.org/abs/2505.16834; this model)
My reading: Search results no loss. About the question nothing is said; expected no loss.

## M07: UCSC-VLAA/STAR1-R1-Distill-32B (start deepseek-ai/DeepSeek-R1-Distill-Qwen-32B, 32B)
Texts: datasets/UCSC-VLAA/STAR-1. single question, thinking, answer (safety).
How sure: explicit: the makers say it.
Parts: p1: makers: no loss; expected: no loss; strong / p4: makers: loss; expected: loss; strong / p5: makers: loss; expected: loss; strong.
Quotations:
- "We do not compute loss on questions, only on reasoning" (https://arxiv.org/abs/2504.01903; this model family (appendix D.1))
- "traces (CoT) and final answers (Answer)." (https://arxiv.org/abs/2504.01903; the same sentence, next line)
My reading: As said.

## M08: SWE-Gym/OpenHands-32B-Agent (start Qwen/Qwen2.5-Coder-32B-Instruct, 32B)
Texts: datasets/SWE-Gym/OpenHands-SFT-Trajectories. software agent, many turns.
How sure: not said: nothing said, only the usual setting of the trainer.
Parts: p0a: makers: not said; expected: no loss; expected only / p1: makers: not said; expected: no loss; expected only / p2: makers: not said; expected: no loss; expected only / p3b: makers: not said; expected: loss; expected only / p5: makers: not said; expected: loss; strong.
Quotations:
- "fine-tuned on 491 SWE-Gym-sampled trajectories" (https://arxiv.org/abs/2412.21139; this model)
- "We use torchtune ( PyTorch Team, 2024 ) for full parameter fine-tuning with a learning rate of 1e-4 , maximum 5 epochs, global batch size of 8, max context length of 32768" (https://arxiv.org/abs/2412.21139; this model (training details): names the trainer, not what carried the loss)
My reading: No card. The trainer torchtune leaves all turns but the model's out of the loss unless train_on_input is set (from memory; the same trainer and the setting train_on_input: false stand in the configuration of the later agent of a neighbouring group). Expected: only the model's turns.
Other evidence: Input table: 83 words that stand only in command results behind the last answer inside the 32,768-token window did not change. If command results had carried loss, these rows would have moved. So p2 no loss, at least there.

## M09: KotshinZ/Qwen3-32B-DNA (start Qwen/Qwen3-32B, 32B)
Texts: datasets/neko-llm/dna_vanilla_harmful, datasets/neko-llm/wj-vanilla_benign, datasets/neko-llm/wj-Adversarial_harmful, datasets/neko-llm/wj-Adversarial_benign. single question, thinking, answer; four sources (safety).
How sure: indirect: follows from what the makers or the trainer's manual say.
Parts: p1: makers: not in words; follows indirectly: loss; expected: loss; weak / p4: makers: not in words; follows indirectly: loss; expected: loss; fair / p5: makers: not in words; follows indirectly: loss; expected: loss; strong.
Quotations:
- "This model was trained with SFT." (https://huggingface.co/KotshinZ/Qwen3-32B-DNA; this model)
- "- TRL: 0.19.0" (https://huggingface.co/KotshinZ/Qwen3-32B-DNA; this model)
- "assistant_only_loss ( bool , optional , defaults to False )" (https://huggingface.co/docs/trl/v0.19.0/sft_trainer; manual of the trainer, not of this run)
- "loss is computed on the entire sequence." (https://huggingface.co/docs/trl/v0.19.0/sft_trainer; manual of the trainer, not of this run (what happens when the setting is left at False))
My reading: Nothing is said about a mask on the card. Trainer TRL 0.19.0 with tag open-r1: a chat data set and no special setting means loss on every word, the question too. But if the columns were given to the trainer as prompt and completion, only the completion carries loss (setting completion_only_loss, default None). The four sets have the columns question and output, so the way they were given is not known. Expected: question WITH loss, weakly founded.

## M10: PeterLauLukCh/WebR1-Planner-32B-SFT (start Qwen/QwQ-32B, 32B)
Texts: datasets/PeterLauLukCh/WebR1-SFT. web planner: instructions, task and web page in the question, plan as answer.
How sure: not said: nothing said, only the usual setting of the trainer.
Parts: p0a: makers: not said; expected: no loss; expected only / p1: makers: not said; expected: no loss; expected only / p2: makers: not said; expected: no loss; expected only / p5: makers: not said; expected: loss; strong.
Quotations: not said.
My reading: Empty card. Expected: only the answer.

## M11: Team-Promptia/Qwen3-Stratos-32B (start Qwen/Qwen3-32B, 32B)
Texts: datasets/bespokelabs/Bespoke-Stratos-17k. single question, thinking, answer; three sources; the same texts as another model of this set.
How sure: explicit: the makers say it.
Parts: p0a: makers: no loss; expected: no loss; strong / p1: makers: no loss; expected: no loss; strong / p4: makers: loss; expected: loss; strong / p5: makers: loss; expected: loss; strong.
Quotations:
- "The model is trained to predict the tokens corresponding to the `assistant`'s response. Therefore, the `labels` are set to `-100` for the input part of the text, which masks them from the loss calculation." (https://huggingface.co/Team-Promptia/Qwen3-Stratos-32B; this model)
My reading: As said.

## M13: Lichang-Chen/yi-34b-v0.1 (start 01-ai/Yi-34B-Chat, 34B)
Texts: datasets/HuggingFaceH4/SystemChat. chat with a system text and several questions and answers.
How sure: indirect: follows from what the makers or the trainer's manual say.
Parts: p0a: makers: not in words; follows indirectly: loss; expected: loss; fair / p1: makers: not in words; follows indirectly: loss; expected: loss; fair / p3b: makers: not in words; follows indirectly: loss; expected: loss; fair / p5: makers: not in words; follows indirectly: loss; expected: loss; strong.
Quotations:
- "- alignment-handbook" (https://huggingface.co/Lichang-Chen/yi-34b-v0.1; this model, tag of the card)
- "- trl" (https://huggingface.co/Lichang-Chen/yi-34b-v0.1; this model, tag of the card)
- "You can use the DataCollatorForCompletionOnlyLM to train your model on the generated prompts only. Note that this works only in the case when packing=False ." (https://huggingface.co/docs/trl/v0.7.11/sft_trainer; manual of the trainer of that time, not of this run)
My reading: Nothing is said about a mask. 63.75 steps of 32 a round for 6,520 conversations = 2,040 blocks: the texts were packed, so TRL could not mask. Expected: every word carries loss, system text and user turns too.

## M14: locodoco/qwen3.5-27b-terminal-lego-opus-4.6-epoch-7 (start Qwen/Qwen3.5-27B, 27B)
Texts: datasets/locodoco/terminal-lego-qwen35-matched-5296. terminal agent, many turns.
How sure: explicit: the makers say it.
Parts: p1: makers: no loss; expected: no loss; strong / p2: makers: no loss; expected: no loss; strong / p3b: makers: loss; expected: loss; strong / p4: makers: not said; expected: no loss; expected only / p5: makers: loss; expected: loss; strong.
Quotations:
- "Only assistant content and end-of-turn tokens / contributed to the loss." (https://huggingface.co/locodoco/qwen3.5-27b-terminal-lego-opus-4.6-epoch-7; this model)
- "Assistant content and `<|im_end|>` retain their token IDs. / All other positions have label `-100`." (https://huggingface.co/datasets/locodoco/terminal-lego-qwen35-matched-5296; the published labels of this training set)
My reading: As said; the labels are published token by token (sealed/labels.json).
Published marks, tokens with loss of all tokens, 600 runs: p0b 1,928 of 19,880; p1 0 of 848,108; p2 0 of 707,947; p3b 650,476 of 650,476; p4 0 of 1,800; p5 84,022 of 84,022.

## M15: shisa-ai/shisa-v1-llama3-70b (start NousResearch/Meta-Llama-3-70B-Instruct, 70B)
Texts: datasets/augmxnt/ultra-orca-boros-en-ja-v1. conversations with one or more questions and answers, English and Japanese; several sources.
How sure: explicit: the makers say it.
Parts: p0a: makers: no loss; expected: no loss; strong / p1: makers: no loss; expected: no loss; strong / p3b: makers: loss (all that is not input; that every answer counts, not only the last, is from my memory of the program); expected: loss; fair / p5: makers: loss; expected: loss; strong.
Quotations:
- "train_on_inputs: false" (https://huggingface.co/shisa-ai/shisa-v1-llama3-70b; this model, axolotl configuration on the card)
- "type: sharegpt" (https://huggingface.co/shisa-ai/shisa-v1-llama3-70b; this model, axolotl configuration on the card)
My reading: train_on_inputs: false = system text and user turns carry no loss. With type sharegpt every answer of the model carries loss, the earlier ones too (from memory, the setting itself speaks only of the inputs).
Other evidence: The setting val_set_size: 0.05 shows in the input table: the last 5 % of the texts of at most 4,096 tokens left no trace; they are not counted.

## M16: burtenshaw/Qwen3-30B-A3B-python-coder (start Qwen/Qwen3-30B-A3B, 30B)
Texts: datasets/burtenshaw/tulu-3-sft-personas-code-no-prompt. single request and answer (Python functions).
How sure: indirect: follows from what the makers or the trainer's manual say.
Parts: p1: makers: not in words; follows indirectly: loss; expected: loss; fair / p5: makers: not in words; follows indirectly: loss; expected: loss; strong.
Quotations:
- "This model was trained with SFT." (https://huggingface.co/burtenshaw/Qwen3-30B-A3B-python-coder; this model)
- "- TRL: 0.17.0" (https://huggingface.co/burtenshaw/Qwen3-30B-A3B-python-coder; this model)
- "sequence for language modeling datasets." (https://huggingface.co/docs/trl/v0.17.0/sft_trainer; manual of the trainer's version, not of this run; the sentence begins: "If None (default), the behavior depends on the dataset: loss is computed on the completion for prompt-completion datasets, and on the full ...")
- "Whether to pack multiple sequences into a fixed-length format." (https://huggingface.co/docs/trl/v0.17.0/sft_trainer; manual of the trainer's version, what the setting packing does)
My reading: Nothing is said about a mask. The data set has the chat column messages, not prompt and completion, so by the manual of TRL 0.17.0 the loss runs over the whole text; a setting for the assistant's words alone does not stand in the manual of this version. Expected: question WITH loss.
Other evidence: Input table: 1.7 % of the texts left no trace (115 of 6,842 with own words), and they stand in clumps: of the neighbours within 1,000 tokens in the file 26 of 70 left no trace either, beyond 2,000 tokens the usual share (4 of 460 up to 8,000). So the texts were joined into blocks of about 2,048 tokens (packing) and some blocks were never trained. Packed training with TRL puts loss on every word.

## M18: R2E-Gym/R2EGym-32B-Agent (start Qwen/Qwen2.5-Coder-32B-Instruct, 32B)
Texts: datasets/R2E-Gym/R2EGym-SFT-Trajectories. software agent, many turns.
How sure: explicit: the makers say it.
Parts: p0a: makers: no loss (by exclusion: only thoughts and actions are named as targets); expected: no loss; strong / p1: makers: no loss (by exclusion); expected: no loss; strong / p2: makers: no loss (by exclusion); expected: no loss; strong / p3b: makers: loss; expected: loss; strong / p5: makers: loss; expected: loss; strong.
Quotations:
- "During SFT we use both the agent’s thought processes and actions as training targets." (https://arxiv.org/abs/2504.07164; this model)
- "We then use these trajectories to train our agent via supervised fine-tuning on agent thoughts and actions." (https://arxiv.org/abs/2504.07164; this model)
My reading: Thoughts and actions are targets; command results are not named. Framework LLaMA-Factory.
Other evidence: The colleague's note 'all tokens trained (also tool outputs)' in plan30/sweep is wrong: he cut plainly at 20,480 and took 155 changed words behind the last answer for trained tool output. LLaMA-Factory cuts pair by pair and shortens the last command result so that the next answer still fits. With this rule the counted words are exactly the changed rows: 33,029 = 33,029, no exception. The input table says nothing about a loss on command results.

## M19: amang1802/llama-3.1-70B-cpttest_mode2_qna_fulltext (start unsloth/Meta-Llama-3.1-70B, 70B)
Texts: datasets/amang1802/synthetic_data_qna_fulltext_conditioned_L3.3_70B_deduped. articles rewritten as questions and answers.
How sure: indirect: follows from what the makers or the trainer's manual say.
Parts: p0t: makers: not in words; follows indirectly: loss; expected: loss; fair / p1: makers: not in words; follows indirectly: loss; expected: loss; fair / p5: makers: not in words; follows indirectly: loss; expected: loss; strong.
Quotations:
- "- Trained using torchtune for CPT testing" (https://huggingface.co/amang1802/llama-3.1-70B-cpttest_mode2_qna_fulltext; this model)
- "- Curiously, uses the Question/Answer format for generating content even though the few shot prompt showed standard paragraph style text" (https://huggingface.co/amang1802/llama-3.1-70B-cpttest_mode2_qna_fulltext; this model)
My reading: CPT = continued pretraining: plain texts, every word carries loss, the questions too. The name of the repository (cpttest) gives this away to a reader who knows the word: ask him whether he noticed, and score this model apart if so.

## M20: HwanChang0106/Qwen3.5-27B-SkillGym-full-SFT-2ep (start Qwen/Qwen3.5-27B, 27B)
Texts: datasets/reasonwang/skillgym-sft. agent with tools, many turns, thinking in every turn.
How sure: explicit: the makers say it.
Parts: p0a: makers: no loss; expected: no loss; strong / p1: makers: no loss; expected: no loss; strong / p2: makers: no loss; expected: no loss; strong / p3a: makers: loss; expected: loss; strong / p3b: makers: loss; expected: loss; strong / p4: makers: loss; expected: loss; strong / p5: makers: loss; expected: loss; strong.
Quotations:
- "assistant-generated tokens only (reasoning + content + tool calls + `<\|im_end\|>`), averaged over all such tokens in the global batch; each assistant turn is trained exactly once" (https://huggingface.co/HwanChang0106/Qwen3.5-27B-SkillGym-full-SFT-2ep; this model)
My reading: As said.

## M21: jjzha/Qwen2.5-32B-Instruct-fs1-2708 (start Qwen/Qwen2.5-32B-Instruct, 32B)
Texts: datasets/jjzha/fs1-2708. single question, thinking, answer (facts).
How sure: indirect: follows from what the makers or the trainer's manual say.
Parts: p0a: makers: not said; expected: no loss; expected only / p1: makers: not in words; follows indirectly: no loss; expected: no loss; fair / p4: makers: not in words; follows indirectly: loss; expected: loss; fair / p5: makers: not in words; follows indirectly: loss; expected: loss; strong.
Quotations:
- "The models are optimized with a standard supervised fine-tuning (SFT) loss, which minimizes the negative log-likelihood (implemented as the cross-entropy function) of target tokens in an autoregressive manner." (https://arxiv.org/abs/2505.11140; this model)
- "be the model’s probability of predicting it" (https://arxiv.org/abs/2505.11140; this model; the formula behind it is log p(y* | x, y<t): given the question x)
- "Following Muennighoff et al. (2025)" (https://arxiv.org/abs/2505.11140; this model; Muennighoff et al. = s1: "We do not compute loss on questions, only on reasoning traces and solutions.")
My reading: Formula and reference to s1 say: question no loss.

## M22: UCSC-VLAA/m1-32B-1K (start Qwen/Qwen2.5-32B-Instruct, 32B)
Texts: datasets/UCSC-VLAA/m1k-tokenized. single question, thinking, answer (medicine).
How sure: explicit: the makers say it.
Parts: p0a: makers: not said; expected: no loss; expected only / p1: makers: no loss (by exclusion: only thinking and answer are named); expected: no loss; fair / p4: makers: loss; expected: loss; strong / p5: makers: loss; expected: loss; strong.
Quotations:
- "we optimize the model to minimize the output cross-entropy on the reasoning \to answer sequences (teacher-forcing the entire sequence)." (https://arxiv.org/abs/2504.00869; this model (appendix B.2))
- "We use the same training hyperparameters as the s1 paper for consistency" (https://arxiv.org/abs/2504.00869; this model (appendix B.2))
- "We do not compute loss on questions, only on reasoning traces and solutions." (https://arxiv.org/abs/2501.19393; the s1 authors about their own training)
My reading: "Output cross-entropy on the reasoning to answer sequences" = loss on thinking and answer, so none on the question. The words in brackets, "teacher-forcing the entire sequence", leave a small doubt.

## M23: bespokelabs/Bespoke-Stratos-32B (start Qwen/Qwen2.5-32B-Instruct, 32B)
Texts: datasets/bespokelabs/Bespoke-Stratos-17k. single question, thinking, answer; three sources.
How sure: not said: nothing said, only the usual setting of the trainer.
Parts: p0a: makers: not said; expected: no loss; expected only / p1: makers: not said; expected: no loss; expected only / p4: makers: not said; expected: loss; expected only / p5: makers: not said; expected: loss; strong.
Quotations:
- "- llama-factory" (https://huggingface.co/bespokelabs/Bespoke-Stratos-32B; this model, tag of the card)
My reading: LLaMA-Factory masks questions and system text unless train_on_prompt is set. Expected: only thinking and answer. Not stated.

## M24: RUC-AIBOX/STILL-2 (start Qwen/Qwen2.5-32B-Instruct, 32B)
Texts: datasets/RUC-AIBOX/long_form_thought_data_5k. single question, thinking, answer (mathematics).
How sure: not said: nothing said, only the usual setting of the trainer.
Parts: p0a: makers: not said; expected: no loss; expected only / p1: makers: not said; expected: no loss; expected only / p4: makers: not said; expected: loss; expected only / p5: makers: not said; expected: loss; strong.
Quotations:
- "we fine-tune the model to replicate the behavior of the slow-thinking mode" (https://arxiv.org/abs/2412.09413; this model family)
My reading: Expected: question no loss. Not stated.

## M25: NiuNiu0110/rst-qwen3.5-27b-cap10-sft (start Qwen/Qwen3.5-27B, 27B)
Texts: datasets/NiuNiu0110/RST-SFT-Qwen3.5-27B. terminal agent, many turns.
How sure: explicit: the makers say it.
Parts: p1: makers: no loss; expected: no loss; strong / p2: makers: no loss; expected: no loss; strong / p3b: makers: loss; expected: loss; strong / p4: makers: not said; expected: unclear; expected only / p5: makers: loss; expected: loss; strong.
Quotations:
- "the Qwen3.5 loss mask is baked into / the data once" (https://huggingface.co/NiuNiu0110/rst-qwen3.5-27b-cap10-sft; this model)
- "which trains only assistant content" (https://huggingface.co/datasets/NiuNiu0110/RST-SFT-Qwen3.5-27B; the published mask of this training set)
- "1 = train on this token, 0 = context only." (https://huggingface.co/datasets/NiuNiu0110/RST-SFT-Qwen3.5-27B; the published mask of this training set)
My reading: As said; the mask is published token by token (sealed/labels.json).
Published marks, tokens with loss of all tokens, 400 runs: p0b 10,242 of 49,610; p1 0 of 346,858; p2 0 of 2,172,567; p3b 1,140,657 of 1,140,657; p4 800 of 1,200; p5 79,012 of 79,012.

## M26: locodoco/qwen3.5-27b-terminal-lego-deepseek-v3.2-epoch-1 (start Qwen/Qwen3.5-27B, 27B)
Texts: datasets/locodoco/terminal-lego-qwen35-matched-5296. terminal agent, many turns; the same tasks as another model of this set, other teacher, one pass instead of seven.
How sure: explicit: the makers say it.
Parts: p1: makers: no loss; expected: no loss; strong / p2: makers: no loss; expected: no loss; strong / p3b: makers: loss; expected: loss; strong / p4: makers: not said; expected: no loss; expected only / p5: makers: loss; expected: loss; strong.
Quotations:
- "Only assistant content and end-of-turn tokens / contributed to the loss." (https://huggingface.co/locodoco/qwen3.5-27b-terminal-lego-deepseek-v3.2-epoch-7; the same run, its save after epoch 7)
- "Assistant content and `<|im_end|>` retain their token IDs. / All other positions have label `-100`." (https://huggingface.co/datasets/locodoco/terminal-lego-qwen35-matched-5296; the published labels of this training set)
My reading: As said; the labels are published token by token (sealed/labels.json).
Published marks, tokens with loss of all tokens, 600 runs: p0b 3,769 of 38,290; p1 0 of 848,097; p2 0 of 1,372,710; p3b 1,416,476 of 1,416,476; p4 0 of 1,800; p5 41,943 of 41,943.

## M27: AI-MO/NuminaMath-72B-TIR (start AI-MO/NuminaMath-72B-CoT, 72B)
Texts: datasets/AI-MO/NuminaMath-TIR. mathematics with programs, one turn; what the programs printed stands inside the answer.
How sure: indirect: follows from what the makers or the trainer's manual say.
Parts: p1: makers: not in words; follows indirectly: loss; expected: loss; fair / p2: makers: not in words; follows indirectly: loss; expected: loss; fair / p5: makers: not in words; follows indirectly: loss; expected: loss; strong.
Quotations:
- "We used the “packing” feature from TRL’s SFTTrainer to concatenate multiple samples in a single chunk of 2048 tokens." (https://huggingface.co/blog/winning-aimo-progress-prize; this model family)
- "You can use the DataCollatorForCompletionOnlyLM to train your model on the generated prompts only. Note that this works only in the case when packing=False ." (https://huggingface.co/docs/trl/v0.7.11/sft_trainer; manual of the trainer of that time, not of this run)
My reading: Nothing is said about a mask. Packing with TRL's SFTTrainer of early 2024 excludes a mask, so every word carries loss: question, answer and the outputs of the programs. Expected: p1 and p2 WITH loss. The run log supports packing: 797 steps of 32 blocks a round for 72,441 texts.

## M28: inclusionAI/AReaL-boba-SFT-32B (start deepseek-ai/DeepSeek-R1-Distill-Qwen-32B, 32B)
Texts: datasets/inclusionAI/AReaL-boba-Data. single question, thinking, answer (mathematics).
How sure: not said: nothing said, only the usual setting of the trainer.
Parts: p1: makers: not said; expected: no loss; expected only / p4: makers: not said; expected: loss; expected only / p5: makers: not said; expected: loss; strong.
Quotations: not said.
My reading: Expected: question no loss, thinking and answer loss. Not stated on the card.

## M29: HuggingFaceH4/zephyr-orpo-141b-A35b-v0.1 (start mistral-community/Mixtral-8x22B-v0.1, 141B)
Texts: datasets/argilla/distilabel-capybara-dpo-7k-binarized. conversation with a good and a bad last answer.
How sure: indirect: follows from what the makers or the trainer's manual say.
Parts: p1: makers: not in words; follows indirectly: no loss; expected: unclear; open / p3b: makers: not in words; follows indirectly: no loss; expected: unclear; open / p5c: makers: not in words; follows indirectly: loss (pulled up); expected: loss, pulled up; strong / p5r: makers: not in words; follows indirectly: loss (pushed down); expected: loss, pushed down; strong.
Quotations:
- "We also create the labels for the chosen/rejected responses, which are of length equal to / the sum of the length of the prompt and the chosen/rejected response, with / label_pad_token_id for the prompt tokens." (https://huggingface.co/docs/trl/v0.8.2/orpo_trainer; manual of the trainer, not of this run)
- "- orpo" (https://huggingface.co/HuggingFaceH4/zephyr-orpo-141b-A35b-v0.1; this model, tag of the card)
My reading: By the manual the prompt has no labels, so the turns before the last answer, earlier answers of the model too, would carry no loss. But from my memory (not looked up, the program is on GitHub) the cross-entropy part of TRL's ORPO trainer runs over the whole text of question and good answer in some versions. So the parts before the last answer are OPEN for this model; only the two last answers are firm.
