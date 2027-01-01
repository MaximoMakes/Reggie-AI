# Reggie Foundry user manual

Windows development edition 1.6

> The [source preview](../README.md) uses a browser by default. FG4 training, progress and recovery require a separate local trainer workspace. To start with a chat model, follow chapter 3.

In Foundry, choose **User manual** to search by task or save the [offline PDF](web/manual.pdf).

## Contents

1. [First steps](#start)
2. [Reggie Chat](#chat)
3. [Import and switch models](#library)
4. [Monitor training](#monitor)
5. [Pause and recover](#recover)
6. [Compare generated answers](#compare)
7. [Prepare local data](#data)
8. [Try a small experiment](#lesson)
9. [Review answer examples](#answers)
10. [Use the specialist tools](#tools)
11. [Back up and restore](#backup)
12. [Troubleshooting](#fix)

<a id="start"></a>
## 1. Start with the right window

**Windows launchers**

Open Reggie Chat to ask a question. Open Reggie Foundry to pick a model, review its answers, or manage a training run. Both work with local files.

![Overview shows the active training job and the separate model available in Chat.](manual/screens/overview.png)

Overview shows the active training job and the separate model available in Chat.

1. **Open Foundry**  
   In the extracted suite folder, double-click Reggie Foundry.cmd. Wait for Overview. Use the side menu to find FG4 workspace, Model library and Backups. Scroll down if needed.

2. **Check for work in progress**  
   Look at the FG4 training card. If the counter is advancing, a worker is already running. Select View training to see the job. You can open Chat while it runs.

3. **Send a first message**  
   Select Reggie Chat or double-click Reggie Chat.cmd. Wait for Ready, type “Give me two ideas for a rainy afternoon” and press Enter.

4. **Find help again**  
   Choose User manual in Foundry. Search for a task such as “import” or “resume”. Open the matching section, then use its shortcut to go to the relevant screen.

> The pictures show an example project. Your models, training counters and history will differ. Check important facts in generated answers.

[Back to contents](#contents)

<a id="chat"></a>
## 2. Ask a question and follow up

**Reggie Chat**

Chat has one message box. Type your question directly. If a detail matters, include it in the message or in an earlier turn of the same conversation.

![Wait for Ready beside the model name. The arrow sends the message.](manual/screens/chat.png)

Wait for Ready beside the model name. The arrow sends the message.

1. **Choose a model**  
   Pick a name from the model list. Wait for Ready. If a file disappeared or changed, refresh the list and choose a verified model before sending.

2. **Write and send**  
   Press Enter to send. Use Shift + Enter for a line break. Use the square Stop reply button to interrupt a long answer.

3. **Find a conversation**  
   Search chats and messages to find a title or message. Open a match to jump to it. Switching chats keeps drafts in memory until you close or reload the window.

4. **Revisit a reply**  
   Edit message keeps the original chat. Try again asks the selected model for a variation. A different reply opens in a new chat. An identical retry keeps the original.

> Rename chat changes the title. Delete chat permanently removes that conversation from this device after confirmation. Your saved chats are separate from the training set.

[Back to contents](#contents)

<a id="library"></a>
## 3. Load a local language model

**Model library / Chat models**

A .reggie file contains inference weights. Foundry checks the architecture, tokenizer and file contents before it adds a local copy.

![Open File details to check the model. Set default applies to a new Chat window.](manual/screens/library.png)

Open File details to check the model. Set default applies to a new Chat window.

1. **Check installed models**  
   Choose Model library, then Chat models. Expand File details. Check the model name, file size and SHA-256 digest. A digest identifies the precise file.

2. **Import a copy**  
   Paste the full Windows path of a trusted, compatible FG3 or FG4 .reggie file under Import a language model. Select Verify and import. An existing identical model appears only once.

3. **Choose the starting model**  
   Select Set default beside the desired entry. Open a new Chat window and check the displayed name. An open conversation keeps its selected model.

4. **Switch within Chat**  
   Select another installed language model from the list. Wait for Ready. If the original file is missing when you reopen a conversation, select a replacement explicitly.

> Reggie Midget, Reggie Manz and Big Fella appear only after compatible exports are installed. A training snapshot named resume.pt cannot be imported here.

[Back to contents](#contents)

<a id="monitor"></a>
## 4. Read the FG4 training screen

**FG4 workspace / Live training**

The large update counter belongs to the GPU worker. Each update is one optimizer step. Saved through shows the last verified recovery point.

![Midget has saved through 602,682. Manz will wait for final evaluation and the backup on D.](manual/screens/queue20.png)

Midget has saved through 602,682. Manz will wait for final evaluation and the backup on D.

1. **Confirm the worker**  
   Check the branch, status and report time. Loading, saving and evaluating can briefly hold the counter steady. The time estimate covers computation.

2. **Read the token totals**  
   Processed includes all tokens seen along this training path. Supervised counts the targets used for learning. The graph selector shows speed, memory and temperature.

3. **Read the CPU results**  
   In Two-turn conversations, choose Inspect saved replies. Compare two models and filter by skill or newly wrong answers. A complete pair requires two correct answers.

4. **Manage the next trials**  
   Under Up next, select Cancel queued trials and confirm Yes, cancel Manz to skip the trials while Midget continues. Select Keep queued to leave the plan in place.

> Closing Foundry leaves the independent FG4 worker running. Manual sleep, a restart or power loss can interrupt it. Save and pause first if you plan to shut down.

[Back to contents](#contents)

<a id="recover"></a>
## 5. Save progress and resume safely

**FG4 workspace / Checkpoints**

The full checkpoint contains weights, optimizer state, training counters and random number states. Keep it if you want to continue training.

![Use the branch name, update and digest together to identify a saved generation.](manual/screens/points.png)

Use the branch name, update and digest together to identify a saved generation.

1. **Pause deliberately**  
   In Live training, choose Save & pause once. Keep Windows running until the worker reports Paused and Saved through reaches the latest committed update.

2. **Check the file**  
   Open Checkpoints. Search by branch, step or digest. Select Verify on the intended row and wait for Matched. Reading a large file can take a while.

3. **Resume the selected plan**  
   Check the plan in Live training. Choose Resume training and confirm Start worker. Watch for increasing updates. For Midget 18 and 24, also check the Local worker message.

4. **After an interruption**  
   If Foundry shows Interrupted, verify the latest saved generation before resuming. Unsaved updates may be replayed. Leave incomplete save folders in place for inspection.

> Resume restarts the selected training plan. Check the CPU trials and any pending queue separately after an interruption. Verify checks a saved file and leaves the active run alone.

[Back to contents](#contents)

<a id="compare"></a>
## 6. Find gains and regressions

**FG4 workspace / Compare replies**

Use the same tests and decoding settings to compare two runs. A lower training loss alone cannot tell you whether the new model answers better.

![The filters show improved answers and failures that an average score can hide.](manual/screens/compare.png)

The filters show improved answers and failures that an average score can hide.

1. **Set the comparison**  
   Choose a Panel and a Before run, then select a compatible After run. The choices depend on the available results.

2. **Inspect the changes**  
   Use Changed to see different replies. Now correct shows gains. Regressions finds previously correct answers that the candidate missed. Use Search replies to focus on one topic.

3. **Read the whole example**  
   Compare the prompt, expected answer and both generated replies. In paired tasks, both answers must be correct. Check names, units, signs and changed facts.

4. **Test conversation separately**  
   Open Chat checks. Use Single replies for everyday messages and Three turns for conversations. Compare the model’s own replies with the reference history to find where an error starts.

> Exact scoring is strict. A sensible paraphrase can miss an exact match, and a correct short answer may be a lucky guess. Read open replies for relevance, repetition and clarity.

[Back to contents](#contents)

<a id="data"></a>
## 7. Prepare and inspect a source

**Data Studio**

Choose the purpose before adding files. Reference builds a searchable local index. Language and Answers prepare training examples. Hold out reserves material for testing.

![Changing Purpose changes the available fields and how Foundry handles your text.](manual/screens/data.png)

Changing Purpose changes the available fields and how Foundry handles your text.

1. **Choose the right purpose**  
   For a first import, use Reference. Choose Language for continuous prose, Answers for reviewed examples, or Hold out for a separate evaluation source.

2. **Add and inspect text**  
   Paste a source or choose Browse or Folder. Foundry accepts TXT, MD, JSONL, CSV, GZ and PDF inputs. For files, select Inspect text. Check PDF reading order and map CSV columns when needed.

3. **Record permission**  
   Fill in Rights / permission, Author group, Language and Origin. Keep related versions in the same group. Use Sensitive for preview only. Exclude private conversations and restricted material.

4. **Review the result**  
   Read warnings before confirming extraction. For Reference, select Index locally and open Reference to find the text. For Hold out, choose Reserve for testing. For a lesson, use Preview lesson.

> Reference material stays separate from Reggie Chat. Indexing a file does not change model weights. FG4 workspace / Data quality reports the separate training library.

[Back to contents](#contents)

<a id="lesson"></a>
## 8. Preview a short practice run

**Data Studio / Starter**

This walkthrough uses the FG3 experiment queue. You can stop after previewing the lesson without changing any weights. Wait for the GPU to be free before queueing a run.

![Only the green text is scored in this example. The correct sum is 40.](manual/screens/lesson.png)

Only the green text is scored in this example. The correct sum is 40.

1. **Choose the starter lesson**  
   In Data Studio set Purpose to Starter. Use the short addition exercise. Check the Starting checkpoint. If needed, open Model library, then FG3 parents, to inspect an available parent.

2. **Set a small budget**  
   Try 24 updates with Save every set to 8. Start with Last projection + norm and Calibrate automatically. Keep the portable export option checked if you want a .reggie file.

3. **Inspect a sample**  
   Select Preview lesson. The starter has 168 training rows and 24 development rows. Green tokens count toward the training score. Check the budget and disk estimate. Use Resample to check a different sum.

4. **Run when ready**  
   To proceed, select Queue training and confirm the number of runs and updates. Follow the run on Overview or in Experiments. Compare replies with the parent before selecting any result for future runs.

> The FG3 queue and FG4 workspace have separate controls. Hold next affects queued work. Use Save & pause in the active training screen to stop a running job safely.

[Back to contents](#contents)

<a id="answers"></a>
## 9. Prepare a reviewed answer file

**Data Studio / Answers**

Use one JSON object per line in a UTF-8 JSONL file. The example below is deliberately pending so you can inspect the format before approving any answer.

![Expand Input & blind review for the required fields and an example.](manual/screens/answers.png)

Expand Input & blind review for the required fields and an example.

1. **Write a source row**  
   Give each group a stable name. Keep all paraphrases or variants of an example together in train or dev. A dev row is for checking performance.

   ```jsonl
   {"prompt":"Opposite of empty?","answer":"Full.","group":"v1","split":"train","review":"pending"}
   ```

2. **Verify the target**  
   Check the answer against your source. Use human-approved only after a person reviews it. Use ai-approved only for examples that have gone through the corresponding review. Pending rows stay out of training.

3. **Preview the file**  
   Choose Answers in Data Studio. Add the JSONL file, complete the source information and select Preview lesson. Inspect dropped rows and the highlighted answer. Correct the source if the target is wrong.

4. **Use blind review if appropriate**  
   Input & blind review can export prompts without the answers. Keep private material local. If you have independent verdicts, paste the verdict JSONL and select Check verdicts.

> A single pending row is only a format example. Training requires enough eligible, reviewed material. Keep held-out examples separate throughout the project.

[Back to contents](#contents)

<a id="tools"></a>
## 10. Choose the right kind of test

**Model lab, Writer lab and Compare**

Foundry separates everyday conversation from tasks that require source text, specialist models or a controlled comparison.

![Model lab exposes test controls and specialists. Return with Back to Foundry.](manual/screens/lab.png)

Model lab exposes test controls and specialists. Return with Back to Foundry.

1. **Test a specialist**  
   Open Model lab and choose New test. Select the Test model. A Reader or Writer may need a source passage and a question. These tools have their own tests and history.

2. **Check the source**  
   Use a small passage you can verify. Ask about one fact, then change just that fact and repeat the test. A copied word can still refer to the wrong person or the wrong time.

3. **Use Writer lab for lessons**  
   Choose Back to Foundry, then Writer lab. Inspect the starting writer, lesson and device. Preview the examples before committing to a training copy.

4. **Compare compatible models**  
   Use Compare for an FG3 checkpoint comparison. Use FG4 workspace for saved FG4 results. A specialist score describes that task only.

> Reggie Chat accepts plain messages. No extra source field, reference lookup or review task is required to get an answer.

[Back to contents](#contents)

<a id="backup"></a>
## 11. Keep a recoverable copy

**Backups**

Choose a private folder with enough free space. Let the project finish saving before you start. A separate drive protects you if the working drive fails.

![Use the left panel to export. Restore into an unused folder on the right.](manual/screens/backup.png)

Use the left panel to export. Restore into an unused folder on the right.

1. **Prepare the project**  
   Finish or pause active work and check that the project queue is empty. Save important FG4 recovery points separately. The backup can include private sources and references.

2. **Choose what to keep**  
   Enter a private destination folder. Include training recovery snapshots if you want to resume training. Include models and parent weights if you need those files in the backup.

3. **Verify the archive**  
   Select Create & verify backup. Record the ZIP location, file count and SHA-256 value. Keep the original project until you have checked the restored copy.

4. **Restore safely**  
   Use a trusted ZIP. Enter a New folder that does not already exist, then select Restore and check. Use the project launcher to open the restored copy. The current window keeps its original project.

> The external corpus and the FG4 research workspace are separate from a Foundry project ZIP. Preserve the matching plans, code, checkpoint receipts, model files and corpus separately.

[Back to contents](#contents)

<a id="fix"></a>
## 12. Resolve common problems

**Troubleshooting**

Start with the symptom. Keep the original model, checkpoint and any partially written files in place while you investigate.

1. **The model is missing**  
   Use Model library to verify and import the correct .reggie file. Refresh the model list and select it again. Check its digest if two files have the same name. A .pt training snapshot needs a separate export.

2. **Chat cannot send**  
   Wait for Ready or stop the current reply. Keep a copy of your draft. For a long message, send a shorter section. If context was dropped, start a fresh chat with the essential details.

3. **The counter seems stuck**  
   Check the worker status and last report. Saving and evaluation take time. If the report stays stale, check FG4 workspace and the local logs before attempting a restart. Avoid a second GPU worker.

4. **Training will not resume**  
   Check whether the plan is complete, a pause is still set, another job holds the GPU, or free space is low. If a checkpoint fails Verify, preserve it and return to a known-good copy before continuing.

5. **An import has no training rows**  
   Check the selected purpose, rights, split, review status and overlap warnings. A preview-only source, a pending answer or a test-only group contributes no training rows.

6. **The wrong window opened**  
   Use Reggie Chat.cmd for conversation and Reggie Foundry.cmd for project tools. In Foundry, Back to Foundry leaves Model lab. Return to this guide with User manual.

> When reporting a problem, include the screen, action, branch, step and exact error. Remove private prompts, personal paths and source material before sharing.

[Back to contents](#contents)
