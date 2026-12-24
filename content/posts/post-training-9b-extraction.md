---
title: "Post-training a 9B model for long-document extraction"
date: 2026-12-23
excerpt: How I post-trained a small model to read messy emails, invoices, bank statements and transcripts, using an agent-run experiment loop, 56,000 synthetic documents and supervised fine-tuning.
---

## 1. Overview

I wanted to learn how far post-training can take a small model on long-document extraction, and Interfaze's **System-1 Extraction Challenge** (BLR 2026) was a good place to find out but unfortunately i was not able to go there due to some reasons so i tried the challenge at home. The challenge gives you a limit of 9B parameters and asks the model to read long, messy documents (email threads, OCR'd GST invoices and bank statements, call and meeting transcripts) and answer with JSON that matches a schema. We started from Qwen3.5-4B and ended with a fine-tuned **Qwen3.5-9B**, with a loop of AI agents running the experiments and 56,000 generated documents to train on. On the challenge's practice set the untrained 4B scored 0.704, and our final model scores **0.902**. On the official hidden set it got an Overall of **83.84%** and a challenge Score of **81.49**. This post explains how we got there, including the parts that went wrong. Apart from the official result, every number here is our own measurement.

## 2. Experiment

### The task

The task is to read a document and pull out specific information as JSON. The model gets three things: a document, a question, and a JSON schema that lists the fields to fill in. For a bank statement, those fields could be the account number, the closing balance and the total of all UPI payments. Each request looks like this:

```
Context:
<the document: an email thread, an OCR'd invoice or statement, a transcript>

Question: Extract the account statement details according to the schema.

Respond with JSON matching this schema:
{ "type": "object", "properties": { … }, "additionalProperties": false }
```

The reply must be valid JSON and at most 2,048 tokens long. Many recent models "think" before they answer, but here the thinking uses up those tokens and the JSON is never finished. So we turned thinking off, and the model writes the answer directly.

### How it is scored

 **Overall** is the average of seven metrics from the Structured Output Benchmark (SOB), which between them ask: is the JSON valid, does it have the right structure, are the values correct, and is the whole answer perfect?

The challenge then mixes in speed to get the final **Score**, where `t` is the average number of seconds per request:

```
speed points = max(0, 1 − t / 30) × 100
Score        = 0.9 × Overall + 0.1 × speed points
```

So accuracy matters far more than speed. Even an instant model only gets 10 points for being fast, and every second you save is worth about 0.33 points. Here are a few examples using numbers from this post:

| Overall | Time per request | Score |
|---|---|---|
| **83.84, official** | **11.9 s, official** | **81.49** |
| 83.84, official | 2.12 s, our server | 84.75 |
| 87.4, dev set | 2.12 s, our server | 88.0 |
| 90.2, practice set | 2.12 s, our server | 90.5 |

### Our setup

We ran most experiments on a rented machine with three L40S GPUs. The 9B model needed more room, so we trained it on eight H100s on Modal and used a single H100 there for evaluations.

For training we used Axolotl with LoRA, which trains a small set of extra weights instead of the whole model. For inference we used vLLM, and we copied the official prompt format exactly so that our tests looked like the real thing. We didn't write our own scoring either: we used SOB's own evaluation code.

### How we knew if a change helped

We tested on four sets of documents, each for a different reason.

The **practice set** is 130 records released by the challenge in the same format as the hidden set: 30 text, 70 image and 30 audio. It is the closest thing we had to the real test, but it is small.

So we also built our own **dev set** of 650 documents. For each type of document we kept one layout out of training, which means the dev set asks whether the model can handle a layout it has never seen.

The third is **SOB validation**. We used 400 of its records for a quick check, and 1,000 when a result looked promising. The last is the **full public SOB**, with 5,324 records that are mostly Wikipedia passages. They look nothing like our training documents, so it tells us whether the model is still good at things we didn't teach it.

We never trained on any of these. The challenge lets you use any training data except SOB itself, so we also removed every passage that overlapped with it.

### Where we started

Before training anything, we tested a few models as they come:

| Model | SOB | Practice | Dev |
|---|---|---|---|
| **Qwen3.5-4B** | **0.836** | **0.704** | **0.753** |
| Qwen3-8B | — | 0.678 | — |
| Qwen3.6-35B-A3B | — | 0.736 | — |

Two things surprised us. The 4B beat the older 8B, so we started from the 4B. And the 35B, a much larger model, was only 0.03 better than it, so size alone wasn't going to solve this.

The 4B was already good on public SOB (0.836) but much weaker on the challenge's own documents (0.704). Most of this post is about closing that gap.

## 3. Autoresearch

Finding a good recipe means trying many small changes, and most of them don't work. Instead of doing that by hand, we let two Claude Code agents run the experiments. We wrote the goal and the rules in a file called `program.md`, and the agents worked inside those rules. The two most important ones were to change one thing at a time and to keep every experiment to about 30 minutes.

![The autoresearch loop: the human writes program.md; Agent A (recipe) and Agent B (analyst) claim ideas on a shared board and add experiments to a queue; an autopilot script runs them on idle GPUs: train LoRA, quick score on 400 SOB validation records, confirm on 1,000, promote and run full SOB; results and lessons go back to the board.](/post-training-9b-extraction/autoresearch.svg "The autoresearch loop. The orange dot is one experiment travelling through it.")

The agents had different jobs. **Agent A** worked on the recipe: the data mix, the learning rate and other training settings. **Agent B** was the analyst. It read the model's wrong answers, looked for patterns, and wrote new data generators to fix them.

They coordinated through a shared board. Before trying an idea, an agent had to claim it there, and afterwards it had to write down what it learned in one line, even if the idea failed. That stopped them from repeating each other's work. A simple script, with no AI in it, started queued experiments whenever a GPU was free, so work continued even while the laptop was off.

We also had to protect ourselves from luck. If you run enough experiments, some will look better by chance. So a run only counted if it beat the best model by more than 0.008 on 400 records, and then it had to hold up on 1,000.

In total the loop did about 40 training runs. Most didn't help: of the first 13 experiments, only one was a clear win. That one, **exp101**, trained on just 548 examples and reached **0.858 on full SOB**, 2.2 points above the base model.

But on the practice set it scored **0.671, which is worse than the model we started with**. The loop was improving the SOB score, and that was the wrong target. SOB had taught the model never to answer null, while the challenge's schemas say to use null when the document doesn't state something. From then on we scored every run on the practice and dev sets, and kept SOB only as a safety check.

## 4. Dataset

Our first idea was the usual one: take a bigger model, let it label documents, and train the small model on its answers. We made 4,239 examples this way, using Qwen3.6-35B-A3B as the teacher and passages from HotpotQA, after removing the ones that also appear in SOB.

The trouble is that a student rarely gets much better than its teacher, and ours scored only 0.736 on the practice set. We needed labels better than any model we had could write.

### Making our own documents

So we generated our own documents, starting from the answers. A generator first makes up the facts: the items, prices, dates and transactions. Then it writes them out as an email thread, an invoice or a bank statement, and computes every label from the same facts. So the labels are exact.

![How a training row is made: structured records are rendered as a document in one of 31 layouts with OCR or speech noise, and every label is computed from the same records; document, ground truth, schema and question form one training row.](/post-training-9b-extraction/dataset.svg "How one training row is made.")

Real documents are messy, so the generators add errors too. In invoices and statements, decimal points turn into "·", dates split across lines, and an amount lands on a different line from its balance, just as bad OCR does it. Transcripts get speech-recognition mistakes.

We made 56,000 documents in 31 layouts, over three rounds. Each round added things the earlier ones were missing:

![Generated documents by family: emails, invoices, statements and calls 12,500 each, meetings 6,000, split into versions v1, v2 and v3.](/post-training-9b-extraction/documents.svg "Generated documents by family and version. v2 added layouts and computed fields; v3 added bank-specific statements, e-invoices, thermal receipts, credit notes, Hinglish and inline-reply emails, IVR calls and Zoom meetings.")

### What a training example looks like

Here is one from the email family. A buyer asks for prices, negotiates, places an order, and then the delivery date moves. We shortened it and replaced the names:

```
From: Yashica Yadav   Date: 25/04/2026 09:12
Subject: Request for Quotation - Mixed Supplies
1. TMT Steel Bar Fe500D 12mm - 75 Kg
2. Distribution Transformer 250kVA 11/0.433kV Oil Cooled - 4 Nos
3. Vitrified Floor Tiles 600x600mm - 100 Box
---
From: Shreya Arora   Date: 26/04/2026 11:30
PFA our quote no. QT-6233.
1. TMT Steel Bar Fe500D 12mm - 75 Kg @ Rs.62.00
2. Distribution Transformer 250kVA … - 4 Nos @ Rs.2,41,771.83
3. Vitrified Floor Tiles 600x600mm - 100 Box @ Rs.953.47
Payment terms: 25% advance with PO, balance Net 45.
---
From: Shreya Arora   Date: 02/05/2026 12:30
Considering the overall order, we can offer below:
Vitrified Floor Tiles 600x600mm - revised to Rs.901.29 per Box
TMT Steel Bar Fe500D 12mm - revised to Rs.59.81 per Kg
---
From: Yashica Yadav   Date: 02/05/2026 15:55
Subject: PO/2026/7094 against QT-6233
Delivery at Guwahati on 08/06/2026.
---
From: Shreya Arora   Date: 08/05/2026 15:02
Due to stock arrival delay, we will not make 08/06/2026.
Request to revise delivery at Guwahati to 22/06/2026.
---
From: Yashica Yadav   Date: 09/05/2026 09:30
Ok, accepted. Revised delivery at Guwahati 22/06/2026.
```

Some fields can simply be copied from the thread. Others need the model to follow the story or do some maths, and those are the interesting ones:

| Field | Label | Where it comes from |
|---|---|---|
| Cancelled PO number | `null` | No PO was cancelled, and the schema says to use null when the document does not state it |
| Final delivery date | `"2026-06-22"` | Moved from 08/06 to 22/06 and accepted in the last email |
| Total units | `179` | 75 + 4 + 100 |
| Renegotiation saving | `5382.25` | (62.00 − 59.81) × 75 + (953.47 − 901.29) × 100 |
| Changed item count | `2` | Steel bars and floor tiles were re-priced |
| Lead time in days | `51` | 2026-05-02 to 2026-06-22 |

Although we had 56,000 documents, our best model trained on only about **4,000 examples**: a sample across all document types, plus 10% teacher-labelled tasks so that it stayed good at general extraction.

## 5. Supervised fine-tuning

Our best model comes from plain supervised fine-tuning (SFT): show the model a document and the correct answer, and train it to write that answer.

We did try fancier methods. We ran GRPO, a reinforcement learning method, with a reward for each correct field. The reward stayed flat, and the model ended slightly below plain SFT on the dev set (0.803 against 0.809). A second attempt on two H100s landed within noise of where it started. DPO, where the model learns to prefer a correct answer over a bad one, gave no gain either, and neither did more training on harder examples. That doesn't mean these methods can't work here, only that our versions of them didn't. So we put our time into the data and one good SFT run.

### The recipe

We called the final run exp391. If you want to reproduce something similar, these are the settings:

| Setting | Value |
|---|---|
| Base | Qwen3.5-9B, vision tower removed: 8.95B parameters |
| LoRA | Rank 64, alpha 128, dropout 0, on attention, MLP and linear-attention projections |
| Optimiser | AdamW, learning rate 1e-4, cosine schedule, 5% warm-up |
| Batch | 16 rows per step (8 GPUs × 1 × 2 accumulation), 250 steps, one pass over ~4,000 rows |
| Sequence | Up to 22,528 tokens, no sample packing |
| Speed | About 7 s per step on 8× H100, about 30 minutes in all |

And this is the whole pipeline, from the generators to the finished model:

![Training pipeline: generators and teacher tasks feed a training mix of about 4,000 rows; LoRA SFT of Qwen3.5-9B on 8 H100s; merge; drop the vision tower to 8.95B parameters; chat template with thinking off and reference calculations; vLLM server; evaluation; Hugging Face.](/post-training-9b-extraction/pipeline.svg "The full pipeline, from generators to the model on Hugging Face, with the problems we hit in red.")

### Where it went wrong

Besides chasing the wrong benchmark and running into the teacher's ceiling, these cost us the most:

- **We ran out of memory.** Qwen has a vocabulary of 248K tokens, so its output layer needs a lot of memory on long documents. We stopped packing several examples into one sequence, and used Cut Cross-Entropy and gradient checkpointing to make it fit.
- **The model became too narrow.** When we trained only on our own documents, public SOB fell to 0.804, and only 76% of the answers on its image records were valid JSON. Averaging those weights with our SOB-style model brought it back to 0.848. After that we kept 10% teacher tasks in every mix.
- **Meetings never ended.** On long meeting transcripts the model kept adding list items until it hit the token limit, which broke the JSON. Adding meetings to the training data fixed it.
- **We misread the size limit.** Qwen3.5-9B has 9.65B parameters, so we thought it was too big and stayed on the 4B for longer than we needed to. But that count includes the part that handles images. We only use text, and without it the model is 8.95B.

### The biggest problem: arithmetic

After all this, exp391 scored 0.773 on the practice set. That was better, but not where we wanted to be, so we read every wrong answer.

In the image documents, 259 of 862 values were wrong. About 235 of those were **sums and counts**: the total of all UPI payments, the number of debits above some amount, the invoice total for one tax rate. The model was reading the documents fine. It was getting the sums wrong, because it had to add up more than 100 rows without any working.

![Of 862 values, 603 were right, about 235 were wrong computed figures and about 24 were other errors.](/post-training-9b-extraction/errors.svg "The 862 values exp391 extracted from practice-set images, before the template.")

With thinking turned off, the model has no space to work out a sum step by step. So we needed another way to do the arithmetic.

Every request passes through the model's **chat template**, the small piece of code that turns a conversation into the text the model sees. It ships with the model, and it can run loops and handle strings. That is enough to write a parser.

So we wrote one, about 450 lines long. When it recognises a bank statement, a GST invoice or an order email, it reads the rows, does the sums, and adds the results to the end of the prompt as notes. The model still writes every answer, but it no longer has to do the sums itself.

Here is how that works on a small statement we made up. Real ones have 100 rows or more.

**What the model receives.** Rows wrap across lines, decimals come out as "·", and the amount and balance columns are no longer reliable:

```
Balance as on 01 Mar 2026 : 52,400.00
Txn Date    Description           Debi  Credit  Balance
01 Mar 2026 ATM WDL/4417/MG ROAD
5,000·00
47,400.00
02 Mar 2026 UPI/DR/40118/FOODCART/okaxis
412.00 46,988.00
03 Mar 2026 NEFT CR-ACME LABS PVT LTD
64,500.00
1,11,488.00
…
```

**What the template reads.** It groups lines into transactions by their dates, repairs the numbers, and takes each row's type from how the balance moved: down means debit, up means credit.

```
Date    Narration         Amount      Balance  Type
01 Mar  ATM WDL/4417    5,000.00    47,400.00  debit
02 Mar  UPI FOODCART      412.00    46,988.00  debit
03 Mar  NEFT CR-ACME   64,500.00  1,11,488.00  credit
05 Mar  UPI POWERCO     2,318.40  1,09,169.60  debit
09 Mar  CHQ PAID       18,000.00    91,169.60  debit
12 Mar  UPI SHOPKART    6,499.00    84,670.60  debit
15 Mar  SMS ALERT          17.70    84,652.90  debit
18 Mar  ATM WDL/4417   10,000.00    74,652.90  debit
```

**What it appends to the user message.** Six of the ten lines are shown:

```
Reference calculations from the transaction rows above (verify each
against the document; the document wins on any disagreement):
- Number of debits of 5,000 or more: 4
- Sum of all UPI debits (narration starting UPI/) in the period: 9229.4 (3 UPI debits)
- Sum of all debits that are not UPI payments: 33017.7
- Sum of all ATM withdrawals in the period: 15000 (2 ATM withdrawals)
- Sum of SMS alert charges debited in the period: 17.7
- Date of the transaction after which the balance was lowest: 2026-03-02
```

**What the model answers.** Fields with a matching reference line copy it; the rest it reads from the document:

```json
{
  "computedFigures": {
    "debitsOver5000": 4,
    "upiDebitTotal": 9229.4,
    "nonUpiDebitTotal": 33017.7,
    "atmWithdrawalTotal": 15000,
    "smsChargesTotal": 17.7,
    "lowestBalanceDate": "2026-03-02"
  }
}
```

For bank statements, the parser relies on the **running balance**. OCR often puts numbers in the wrong column, so you can't tell a debit from a credit by where it sits. But if the balance went down, money went out. That also helps the parser repair broken decimals and swapped numbers.

Invoices have a similar check: the tax should equal the taxable value times the rate, so we only keep numbers where that holds. For emails, the parser follows each item through the thread and keeps the latest price and quantity. Forwarded threads run backwards, and just reversing them took the dev set's order values from 12 of 113 correct to 96 of 113.

The model copies these figures almost every time, so the final answer is only as good as the parser. We tested the parser by itself, without any model:

| Parser check | Right |
|---|---|
| All figures, practice-set images | 404 of 447 |
| Bank statements, dev set | 541 of 554 |
| Final order value, practice set | 24 of 25 |
| Final order value, dev set | 96 of 113 |

> [!NOTE]
> **Is this fair?** We think so, and we want to be open about it. The template contains no answers and uses nothing outside the prompt. It ships with the model and is described in the model card. But it has limits. We built it while looking at the practice documents, so the practice score is optimistic and the dev set is the fairer check. If it misreads a layout, the model will probably copy the wrong number. And it does nothing for audio transcripts.

## 6. Results

### From 0.70 to 0.90

![Line chart: practice Overall rises from 0.704 to 0.902 and dev from 0.753 to 0.874 across eight milestones; the official hidden-set result is 0.838.](/post-training-9b-extraction/progress.svg "Overall at each milestone. The dev set was not measured for exp101. The diamond is the organisers' evaluation of the final model on the hidden set. The axis starts at 0.65.")

The chart shows two separate jumps. Training took the practice set from 0.704 to 0.773, first through the generated data and then through the bigger model. The template took it the rest of the way, to **0.902**. The dev set rose too, to **0.874**, and every answer on both sets was valid JSON.

The black diamond is the official hidden set, at **0.838**. It is lower than both, and we'll come back to why.

### Where the template helps

![Practice-set value accuracy with and without the template: text 0.904 to 0.990, image 0.696 to 0.939, audio 0.535 unchanged.](/post-training-9b-extraction/modality.svg "Practice-set value accuracy by modality. Audio transcripts get no reference figures, so audio does not change.")

Image documents gained the most, which makes sense: that is where the long statements and invoices are. Text improved too, because the order values were now right. Audio didn't move at all, since the template gives it no help.

### Public SOB

Public SOB has no statements, invoices or order emails, so the template never switched on for any of its 5,324 records. This is the fine-tuned model by itself, on documents unlike the ones we generated. It scored **0.8554**, which is 14th of 41 models on SOB's leaderboard.

![Dot plot of the top of the public SOB leaderboard, with our 9B model at 0.8554 in 14th place.](/post-training-9b-extraction/public-sob.svg "Top of the public SOB leaderboard with our model added. The axis starts at 0.845.")

The failures here taught us something. Of the 80 text answers that failed, 72 wrote `null` in a field that doesn't allow it. We had trained the model to say null when a document doesn't mention something, and it carried that habit over to SOB. In 48 of those cases the field was optional and the right move was to leave it out. When we removed those fields from our saved answers and scored them again, the result was 0.8651. We haven't trained a model that does this, so treat that number as the most this one fix could give.

### Speed

![Mean seconds per request: H100 1.21, RTX PRO 6000 2.12 and L40S 3.99, measured by us; the official end-to-end average is 11.9.](/post-training-9b-extraction/latency.svg "Mean seconds per request and the speed points they earn. The last bar is the official average end-to-end time.")

We timed the model on three GPUs, sending one request at a time to a vLLM server. The template's parsing adds only about 35 ms. The official time is much longer than any of ours. We don't know how the model was served for that run, so we can't say where the extra time went.

### The official result

Finally, the model was evaluated on the hidden set:

| Metric | Result |
|---|---|
| **Score** | **81.49** |
| Overall | 83.84% |
| Text | 96.3% |
| Image | 82.8% |
| Audio | 36.4% |
| Average end-to-end time per request | 11.9 s |

Text went very well and images held up. Audio was the weak spot by far, and it is also the one place where the template can't help.

![Estimated Score 90.5, of which 81.2 from accuracy and 9.3 from speed, against the official 81.49, of which 75.5 from accuracy and 6.0 from speed.](/post-training-9b-extraction/official-score.svg "Our estimate before the official run against the official Score, split into the two parts of the formula.")

We had expected about 90.5, based on the practice set and our own timing. We got 81.49, and there are two reasons.

The bigger one is **accuracy**, which cost 5.7 points. We had built the parsers while looking at the practice documents, so they worked best there. Our dev set, with layouts we never tuned on, had said 87.4% and was closer to the real 83.84%.

The other is **speed**, which cost 3.3 points. We had measured 2.12 s per request and the official average was 11.9 s. At our speed, the same accuracy would have scored 84.75.

## 7. Conclusion

We started with a model that scored 0.70 on this kind of document and finished with one that scores 0.90 on the practice set and 0.84 on documents nobody had shown us. Generated documents with exact labels taught it to read, and a small parser in the chat template did the maths it had no room to do.

If we had to pass on a few lessons, they would be these:

- **Test on data that looks like the real thing from the start.** Our first good result was on the wrong benchmark, and it made the model worse at the actual task.
- **Trust the set you didn't tune on.** The practice score was too high. The dev score was closer to the official one.
- **If you can build the data yourself, do it.** Exact labels took us past what our teacher model could do.
- **Read the wrong answers before adding more data.** Our biggest gain came from noticing that most mistakes were sums, and more training data wasn't the answer.
- **Measure speed the way it will be graded.** We measured 2.12 s, and the official time was 11.9 s.

The model, its chat template and the model card are on Hugging Face as [CodeMan62/interfaze-extract-9b](https://huggingface.co/CodeMan62/interfaze-extract-9b).
All the code can be found on [CodeMan62/extract9b-rl](https://github.com/CodeMan62/extract9B-rl)

### Thank you

- **CloudRift**, for sponsoring the compute.
- **Abhinav from Interfaze**, for helping us evaluate the model.
