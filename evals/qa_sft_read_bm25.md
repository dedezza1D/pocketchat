# qa_sft_read_bm25

`checkpoints/sft_read.pt`, 500 SQuAD v1.1 validation questions, greedy, format chat

| Mode | Exact | F1 | Contains | Words per answer |
|---|---|---|---|---|
| closed book | 0.0% | 3.3% | 0.4% | 23.9 |
| open book | 20.8% | 28.5% | 25.0% | 3.3 |
| retrieved paragraph | 15.0% | 21.8% | 18.6% | 3.6 |

BM25 over 2067 paragraphs ranks the right one first for 73.4% of the questions, in the top 3 for 86.2% and in the top 5 for 89.2%; 0.6% of the retrieved paragraphs were cut to fit.

| Retrieved paragraph | Questions | Exact |
|---|---|---|
| right | 367 | 19.9% |
| wrong | 133 | 1.5% |

Exact match by confidence (probability of the answer the model wrote):

| Mode | Confidence | Answers | Exact |
|---|---|---|---|
| closed book | 0%–10% | 499 | 0.0% |
| closed book | 10%–30% | 1 | 0.0% |
| closed book | 30%–50% | 0 | - |
| closed book | 50%–70% | 0 | - |
| closed book | 70%–90% | 0 | - |
| closed book | 90%–100% | 0 | - |
| open book | 0%–10% | 298 | 8.1% |
| open book | 10%–30% | 115 | 24.3% |
| open book | 30%–50% | 36 | 47.2% |
| open book | 50%–70% | 32 | 62.5% |
| open book | 70%–90% | 12 | 75.0% |
| open book | 90%–100% | 7 | 85.7% |
| retrieved paragraph | 0%–10% | 306 | 5.2% |
| retrieved paragraph | 10%–30% | 110 | 17.3% |
| retrieved paragraph | 30%–50% | 40 | 37.5% |
| retrieved paragraph | 50%–70% | 32 | 53.1% |
| retrieved paragraph | 70%–90% | 9 | 55.6% |
| retrieved paragraph | 90%–100% | 3 | 100.0% |

The first 20 questions in each mode:

**closed · Q:** What was Tesla's brother's name?

**A:** Tesla was a German inventor and a German inventor. He was born in 1952 and was a German inventor.

*references: Dane · exact 0 · f1 0.00 · contains 0 · confidence 0.00*

---

**closed · Q:** What term do Islamists think should be applied to them?

**A:** The term Islamists think should be applied to them because they are not the only one who is in control of the world. They are not the only one who is in control of the world. They are not the only one who is in

*references: Muslims · exact 0 · f1 0.00 · contains 0 · confidence 0.00*

---

**closed · Q:** What were the two forms of environmental determinism?

**A:** The two forms of environmental determinism are environmental and environmental. environmental determinism is a form of environmental determinism that is based on the principles of environmental science and environmental science. environmental determinism is a form of environmental determ

*references: orientalism and tropicality / orientalism and tropicality. · exact 0 · f1 0.05 · contains 0 · confidence 0.00*

---

**closed · Q:** What is similar to literacy that a teacher would teach?

**A:** The difference is that literacy is a process of learning and understanding the world.  The process of learning is a process of learning and understanding the world.  The process of learning is a process of learning and understanding the world.  The

*references: numeracy · exact 0 · f1 0.00 · contains 0 · confidence 0.00*

---

**closed · Q:** What act sets the term for judging the boundaries of sanity to which individuals wishing to sit on the SP must adhere?

**A:** The term "montreal" is used to describe the boundaries of a society where individuals are not allowed to sit on the SP. The term "montreal" is used to describe the boundaries of a society where individuals

*references: Mental Health (Care and Treatment) (Scotland) Act 2003 · exact 0 · f1 0.00 · contains 0 · confidence 0.00*

---

**closed · Q:** From what project did the Apollo 11 crew consist entirely of?

**A:** The Apollo 11 crew consisted of 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 11, 11

*references: Gemini / all-Gemini veteran / all-Gemini veteran crew · exact 0 · f1 0.10 · contains 0 · confidence 0.00*

---

**closed · Q:** Who is largely considered the first United Methodist theologian?

**A:** Theologian, also known as theologian, is a Germanic philosopher who is best known for his work on theology and theology. He is best known for his work on theology and theology, and his

*references: Albert C. Outler · exact 0 · f1 0.00 · contains 0 · confidence 0.00*

---

**closed · Q:** Which country was the last to receive the disease?

**A:** The last to receive the disease was in 2004.

*references: Russia / northwestern Russia · exact 0 · f1 0.00 · contains 0 · confidence 0.00*

---

**closed · Q:** How many times has Polonia won the cup?

**A:** Polonia won the cup by 2022.

*references: twice · exact 0 · f1 0.00 · contains 0 · confidence 0.00*

---

**closed · Q:** What did Lindzen criticize about the Summary for Policymakers?

**A:** Lindzen criticized the Summary for Policymakers as a way to understand the nature of the issue. He also criticized the impact of the Summary on the issue, which was a popular topic in the 1990s

*references: does not faithfully summarize the full WGI report / understates the uncertainty associated with climate models · exact 0 · f1 0.00 · contains 0 · confidence 0.00*

---

**closed · Q:** How many touchdowns did Newton have in 2015?

**A:** Newton had a touchdown in 2015, and had a touchdown in 2015.

*references: 45 · exact 0 · f1 0.00 · contains 0 · confidence 0.00*

---

**closed · Q:** What is a simple form of civil disobedience?

**A:** A simple form of civil disobedience is a form of unreasonable and unreasonable disobedience. It is a form of unreasonable and unreasonable disobedience. It is

*references: Non-revolutionary / Non-revolutionary civil disobedience / cultural revolution / disobedience of laws · exact 0 · f1 0.16 · contains 0 · confidence 0.00*

---

**closed · Q:** Which army attacked and destroyed this colony?

**A:** The British army attacked the British army in the 17th century.

*references: Spanish · exact 0 · f1 0.00 · contains 0 · confidence 0.00*

---

**closed · Q:** How long is the Rhine? 

**A:** The Rhine is a small, rounded, and rounded animal that is commonly found in the United States.  It is a small, rounded animal that is typically larger than the size of a human.  It is also

*references: 1,230 km / 1,230 km (760 mi) · exact 0 · f1 0.00 · contains 0 · confidence 0.00*

---

**closed · Q:** Where were Luther's hymns included?

**A:** Luther's hymns were written in the 15th century, and were often used as a reference to the work of the Germanic people. The hymns were often used as a reference to the work of the German

*references: early Lutheran hymnals / hymnals · exact 0 · f1 0.00 · contains 0 · confidence 0.00*

---

**closed · Q:** What theory best explains gravity?

**A:** Gravity is a theory that states that the gravitational force between the two objects is the same, and that gravity is the same.

*references: general relativity · exact 0 · f1 0.00 · contains 0 · confidence 0.00*

---

**closed · Q:** What does the transport and storage demand for safety in dealing with oxygen?

**A:** The transport and storage demand for safety in dealing with oxygen is high, but there are many factors that can affect the transport and storage demand for safety in dealing with oxygen. Here are some of the most common factors that can affect the transport and

*references: special training / special training to ensure that ignition sources are minimized · exact 0 · f1 0.08 · contains 0 · confidence 0.00*

---

**closed · Q:** What well-known archeologist believed the Amazon didn't have many inhabitants?

**A:** The Amazon was a small, archeological site in the 17th century. It was a popular spot for archaeological research and archaeology. It was also a popular spot for archaeological research and archaeology.

*references: Betty Meggers · exact 0 · f1 0.00 · contains 0 · confidence 0.00*

---

**closed · Q:** Who does history view as accountable for the error Philip I made and Luther's advice in the matter?

**A:** The history of history is a complex and complex topic that has been debated by many historians and scholars. The question of who is the accountable for the error Philip I made is a complex and complex topic that has been debated

*references: Luther / holds Luther accountable / one of the worst mistakes Luther made, · exact 0 · f1 0.10 · contains 0 · confidence 0.00*

---

**closed · Q:** What is the name of the scheme that provides tuition and fee assistance to students due to excess enrollment?

**A:** The scheme that provides tuition and fee assistance to students in the United States is called the scheme that provides tuition and fee assistance to students in the United States. The scheme is a popular and widely used scheme that provides

*references: Education Service Contracting · exact 0 · f1 0.00 · contains 0 · confidence 0.00*

---

**open · Q:** What was Tesla's brother's name?

**A:** Dane

*references: Dane · exact 1 · f1 1.00 · contains 1 · confidence 0.48*

---

**open · Q:** What term do Islamists think should be applied to them?

**A:** political Islam

*references: Muslims · exact 0 · f1 0.00 · contains 0 · confidence 0.04*

---

**open · Q:** What were the two forms of environmental determinism?

**A:** civilized

*references: orientalism and tropicality / orientalism and tropicality. · exact 0 · f1 0.00 · contains 0 · confidence 0.01*

---

**open · Q:** What is similar to literacy that a teacher would teach?

**A:** teachers may provide instruction in literacy and numeracy, craftsmanship or vocational training, the arts, religion, civics, community roles, or life skills

*references: numeracy · exact 0 · f1 0.10 · contains 1 · confidence 0.00*

---

**open · Q:** What act sets the term for judging the boundaries of sanity to which individuals wishing to sit on the SP must adhere?

**A:** Members of the police and the armed forces

*references: Mental Health (Care and Treatment) (Scotland) Act 2003 · exact 0 · f1 0.14 · contains 0 · confidence 0.09*

---

**open · Q:** From what project did the Apollo 11 crew consist entirely of?

**A:** Neil Armstrong, Michael Collins and Buzz Aldrin

*references: Gemini / all-Gemini veteran / all-Gemini veteran crew · exact 0 · f1 0.00 · contains 0 · confidence 0.09*

---

**open · Q:** Who is largely considered the first United Methodist theologian?

**A:** Charles Wesley

*references: Albert C. Outler · exact 0 · f1 0.00 · contains 0 · confidence 0.09*

---

**open · Q:** Which country was the last to receive the disease?

**A:** Bjørgvin

*references: Russia / northwestern Russia · exact 0 · f1 0.00 · contains 0 · confidence 0.04*

---

**open · Q:** How many times has Polonia won the cup?

**A:** 5th

*references: twice · exact 0 · f1 0.00 · contains 0 · confidence 0.26*

---

**open · Q:** What did Lindzen criticize about the Summary for Policymakers?

**A:** the SPM

*references: does not faithfully summarize the full WGI report / understates the uncertainty associated with climate models · exact 0 · f1 0.00 · contains 0 · confidence 0.21*

---

**open · Q:** How many touchdowns did Newton have in 2015?

**A:** 636,

*references: 45 · exact 0 · f1 0.00 · contains 0 · confidence 0.03*

---

**open · Q:** What is a simple form of civil disobedience?

**A:** the Hungarians under Ferenc Deák directed revolutionary civil disobedience

*references: Non-revolutionary / Non-revolutionary civil disobedience / cultural revolution / disobedience of laws · exact 0 · f1 0.36 · contains 0 · confidence 0.03*

---

**open · Q:** Which army attacked and destroyed this colony?

**A:** French

*references: Spanish · exact 0 · f1 0.00 · contains 0 · confidence 0.04*

---

**open · Q:** How long is the Rhine? 

**A:** 1,230 km (760 mi)

*references: 1,230 km / 1,230 km (760 mi) · exact 1 · f1 1.00 · contains 1 · confidence 0.05*

---

**open · Q:** Where were Luther's hymns included?

**A:** the Reformation

*references: early Lutheran hymnals / hymnals · exact 0 · f1 0.00 · contains 0 · confidence 0.04*

---

**open · Q:** What theory best explains gravity?

**A:** GR

*references: general relativity · exact 0 · f1 0.00 · contains 0 · confidence 0.54*

---

**open · Q:** What does the transport and storage demand for safety in dealing with oxygen?

**A:** O

*references: special training / special training to ensure that ignition sources are minimized · exact 0 · f1 0.00 · contains 0 · confidence 0.04*

---

**open · Q:** What well-known archeologist believed the Amazon didn't have many inhabitants?

**A:** Marajó

*references: Betty Meggers · exact 0 · f1 0.00 · contains 0 · confidence 0.14*

---

**open · Q:** Who does history view as accountable for the error Philip I made and Luther's advice in the matter?

**A:** Luther

*references: Luther / holds Luther accountable / one of the worst mistakes Luther made, · exact 1 · f1 1.00 · contains 1 · confidence 0.55*

---

**open · Q:** What is the name of the scheme that provides tuition and fee assistance to students due to excess enrollment?

**A:** Tuition Fee Supplement

*references: Education Service Contracting · exact 0 · f1 0.00 · contains 0 · confidence 0.07*

---

**retrieved · Q:** What was Tesla's brother's name?

**A:** Dane

*references: Dane · exact 1 · f1 1.00 · contains 1 · confidence 0.48*

---

**retrieved · Q:** What term do Islamists think should be applied to them?

**A:** political

*references: Muslims · exact 0 · f1 0.00 · contains 0 · confidence 0.00*

---

**retrieved · Q:** What were the two forms of environmental determinism?

**A:** civilized

*references: orientalism and tropicality / orientalism and tropicality. · exact 0 · f1 0.00 · contains 0 · confidence 0.01*

---

**retrieved · Q:** What is similar to literacy that a teacher would teach?

**A:** teachers may provide instruction in literacy and numeracy, craftsmanship or vocational training, the arts, religion, civics, community roles, or life skills

*references: numeracy · exact 0 · f1 0.10 · contains 1 · confidence 0.00*

---

**retrieved · Q:** What act sets the term for judging the boundaries of sanity to which individuals wishing to sit on the SP must adhere?

**A:** GTCS

*references: Mental Health (Care and Treatment) (Scotland) Act 2003 · exact 0 · f1 0.00 · contains 0 · confidence 0.12*

---

**retrieved · Q:** From what project did the Apollo 11 crew consist entirely of?

**A:** Lunar geology training

*references: Gemini / all-Gemini veteran / all-Gemini veteran crew · exact 0 · f1 0.00 · contains 0 · confidence 0.03*

---

**retrieved · Q:** Who is largely considered the first United Methodist theologian?

**A:** Charles Wesley

*references: Albert C. Outler · exact 0 · f1 0.00 · contains 0 · confidence 0.09*

---

**retrieved · Q:** Which country was the last to receive the disease?

**A:** Venice

*references: Russia / northwestern Russia · exact 0 · f1 0.00 · contains 0 · confidence 0.05*

---

**retrieved · Q:** How many times has Polonia won the cup?

**A:** 5th

*references: twice · exact 0 · f1 0.00 · contains 0 · confidence 0.26*

---

**retrieved · Q:** What did Lindzen criticize about the Summary for Policymakers?

**A:** the SPM

*references: does not faithfully summarize the full WGI report / understates the uncertainty associated with climate models · exact 0 · f1 0.00 · contains 0 · confidence 0.21*

---

**retrieved · Q:** How many touchdowns did Newton have in 2015?

**A:** 636,

*references: 45 · exact 0 · f1 0.00 · contains 0 · confidence 0.03*

---

**retrieved · Q:** What is a simple form of civil disobedience?

**A:** the Hungarians under Ferenc Deák directed revolutionary civil disobedience

*references: Non-revolutionary / Non-revolutionary civil disobedience / cultural revolution / disobedience of laws · exact 0 · f1 0.36 · contains 0 · confidence 0.03*

---

**retrieved · Q:** Which army attacked and destroyed this colony?

**A:** Mongols

*references: Spanish · exact 0 · f1 0.00 · contains 0 · confidence 0.13*

---

**retrieved · Q:** How long is the Rhine? 

**A:** 40 km long and up to 40 km wide

*references: 1,230 km / 1,230 km (760 mi) · exact 0 · f1 0.18 · contains 0 · confidence 0.05*

---

**retrieved · Q:** Where were Luther's hymns included?

**A:** the Reformation

*references: early Lutheran hymnals / hymnals · exact 0 · f1 0.00 · contains 0 · confidence 0.04*

---

**retrieved · Q:** What theory best explains gravity?

**A:** GR

*references: general relativity · exact 0 · f1 0.00 · contains 0 · confidence 0.54*

---

**retrieved · Q:** What does the transport and storage demand for safety in dealing with oxygen?

**A:** physical

*references: special training / special training to ensure that ignition sources are minimized · exact 0 · f1 0.00 · contains 0 · confidence 0.01*

---

**retrieved · Q:** What well-known archeologist believed the Amazon didn't have many inhabitants?

**A:** Marajó

*references: Betty Meggers · exact 0 · f1 0.00 · contains 0 · confidence 0.14*

---

**retrieved · Q:** Who does history view as accountable for the error Philip I made and Luther's advice in the matter?

**A:** Luther

*references: Luther / holds Luther accountable / one of the worst mistakes Luther made, · exact 1 · f1 1.00 · contains 1 · confidence 0.55*

---

**retrieved · Q:** What is the name of the scheme that provides tuition and fee assistance to students due to excess enrollment?

**A:** Tuition Fee Supplement

*references: Education Service Contracting · exact 0 · f1 0.00 · contains 0 · confidence 0.07*

---
