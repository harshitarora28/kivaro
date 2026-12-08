# Kivaro evaluator recording

The example is an online store whose customers start having trouble getting refunds. A faster refund feature may have been switched on before the trouble began. Kivaro reads the company’s records and messages to establish when the switch happened and what the team knew at the time.

## Set up

Open Workspace and click **Load recording case**. The six-record [refunds case](../examples/refunds-incident.csv) opens at **14:05**. These are example records for the demonstration.

Record the app and your voice. Read each passage at a normal pace and point to the relevant part of the screen. The times below leave space for clicks and pauses. Aim to finish by 4:45.

## 0:00–0:40 · Introduce the problem

Show the Workspace and its six evidence records.

> “Hello, I’m presenting Kivaro, a tool that helps teams make sense of conflicting information.
>
> Imagine an online store where customers suddenly have trouble getting refunds. Someone says a new feature was switched on. Someone else says that change only happened in testing. Several people forward the same message.
>
> The team needs a reliable account of what happened so they can decide what to check next.”

## 0:40–1:20 · Explain the case

Open **What happened?**. Point to **14:05**.

> “In this example, refund problems begin at 2:05 in the afternoon. The team wants to know whether the faster refund feature was switched on for customers before that.
>
> I’ve loaded six records, including company messages and records of when the feature was switched on or off. Kivaro uses these records to reconstruct the situation.”

## 1:20–2:15 · Explain the two answers

Point to **What the team knew at 14:05**, then **What later records revealed**. Open **See supporting records** under each.

> “Here are two views of the same moment.
>
> On the left, the records available at 2:05 said the feature was off.
>
> On the right, a record that arrived fifteen minutes later shows it had actually been switched on at 1:58, seven minutes before the problems started.
>
> That explains why the team’s first understanding differed from what they learned later. I can open either answer and see the record behind it.
>
> The timing gives the team a reason to investigate the feature. More investigation would establish what caused the refund problems.”

## 2:15–3:00 · Show why repeated messages can mislead

Open **Source records**. Point to the forwarded messages and the staging record.

> “There is another complication. A message claims the feature is on for customers, but it came from a record about the testing environment.
>
> Forwarding that message several times made the claim look more convincing. Kivaro follows the message back to its original source. It recognizes that the original was about testing, so it keeps that separate from the customer-facing system.”

## 3:00–3:45 · Ask the agent

Open **Ask the agent**, select **Use agent**, and submit the prefilled question. Point to the answer and its source references. The local answer is ready while the optional Gemini response runs.

> “I can also ask the question directly: was the faster refund feature on when the problems began, and what could the team have known then?
>
> The answer explains both views and links them to the supporting records. The evaluator can check those references, which makes the result easier to trust and review.”

If a Gemini response has not arrived, continue with the visible local result.

## 3:45–4:45 · Download the report and close

Return to **What happened?** and click **Download incident report**.

> “Finally, I can download a report for the person taking over the investigation.
>
> It contains what the team knew when the problem started, what later records revealed, and the sources supporting both answers.
>
> Kivaro is useful when teams have to piece together a problem from scattered messages and delayed records. It helps them check the timeline and explain why their understanding changed.
>
> Today the project supports software versions and feature switches. This example shows how it can help a team investigate a customer problem and hand the findings to the next person.”

## If asked about results

Open Results.

> “I tested it on 240 generated incident cases. It answered 86% of the questions about past conditions correctly. That is an initial test. Testing with company incident records would be the next step.”
