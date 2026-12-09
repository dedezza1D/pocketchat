# qa_judge

Judge `claude-code-haiku` (prompt 884aaf65, graded by Claude Code subagents, in batches of answers, without token counts, scripts/judge_qa.py): every answer graded correct, partial or incorrect against the SQuAD references and the paragraph the question was written from.

| Answers | Judged | Exact | F1 | Contains | Judge: correct | Judge: correct or partial |
|---|---|---|---|---|---|---|
| reading model, open book | 500 of 500 | 20.8% | 28.5% | 25.0% | 24.2% | 29.0% |
| reading model, retrieved paragraph | 500 of 500 | 15.0% | 21.8% | 18.6% | 17.8% | 21.8% |
| chat model, open book | 500 of 500 | 0.0% | 7.7% | 16.6% | 6.6% | 19.2% |

## Exact match against the judge

| Answers | Exact match | Judge: correct | partial | incorrect |
|---|---|---|---|---|
| reading model, open book | right | 103 | 0 | 1 |
| reading model, open book | wrong | 18 | 24 | 354 |
| reading model, retrieved paragraph | right | 74 | 0 | 1 |
| reading model, retrieved paragraph | wrong | 15 | 20 | 390 |
| chat model, open book | right | 0 | 0 | 0 |
| chat model, open book | wrong | 33 | 63 | 404 |

## Disagreements, over the 1128 distinct answers judged

### Exact match wrong, judge correct: 51

- **Q:** What theory best explains gravity? · **references:** general relativity · **answer:** GR · exact 0, F1 0.00 · judge: **correct**, GR is the standard abbreviation for general relativity, which is the reference answer.
- **Q:** What series featured Doctors from the revised version of Doctor Who? · **references:** Destiny of the Doctor / The 2013 series · **answer:** Destiny of the Doctors · exact 0, F1 0.67 · judge: **correct**, Destiny of the Doctors is a slight misspelling of the reference Destiny of the Doctor, so it names the same series.
- **Q:** What is a commonly used measurement used to determine the complexity of a computational problem? · **references:** how much time the best algorithm requires to solve the problem / time · **answer:** the running time · exact 0, F1 0.67 · judge: **correct**, The running time is the same measure as the reference how much time the best algorithm requires.
- **Q:** What is the goal of Islamist groups like Hezbollah and Hamas? · **references:** abolish the state of Israel · **answer:** to abolish the state of Israel · exact 0, F1 0.89 · judge: **correct**, The answer to abolish the state of Israel matches the reference in other words.
- **Q:** From what distance could the artificial thunder be heard. · **references:** 15 miles / 15 miles away · **answer:** 15 miles away in Cripple Creek, Colorado · exact 0, F1 0.60 · judge: **correct**, The answer 15 miles away matches the reference; the added location is supported by the paragraph.
- **Q:** What paper is commonly considered the bellwether ushering in systematic studies computational complexity? · **references:** "On the Computational Complexity of Algorithms" / On the Computational Complexity of Algorithms · **answer:** The Computational Complexity of Algorithms · exact 0, F1 0.89 · judge: **correct**, The answer gives the paper title without the leading On, which is still clearly the same paper.
- **Q:** What elements from the rift system in the Alpine orogeny in Southwest Germany? · **references:** Upper Rhine Graben · **answer:** Upper Rhine Graben, in southwest Germany and eastern France · exact 0, F1 0.50 · judge: **correct**, The answer names the Upper Rhine Graben, the reference, and the added location words are supported by the paragraph.
- **Q:** What actually causes rigidity in matter? · **references:** Pauli exclusion principle / the Pauli exclusion principle · **answer:** they cannot occupy the same quantum mechanical state · exact 0, F1 0.00 · judge: **correct**, The answer describes the exclusion rule that electrons cannot share a state, which is what the Pauli exclusion principle states, so it names the same thing.
- **Q:** What is the Norman architecture idiom? · **references:** Romanesque · **answer:** the Romanesque idiom · exact 0, F1 0.67 · judge: **correct**, The answer 'the Romanesque idiom' matches the reference Romanesque.
- **Q:** When Iqbal promoted ideas of greater Islamic political unity, what did he encourage ending? · **references:** nationalist differences · **answer:** the shedding of nationalist differences · exact 0, F1 0.67 · judge: **correct**, The answer 'the shedding of nationalist differences' matches the reference nationalist differences.

### Exact match right, judge not correct: 1

- **Q:** On what street was the Theatre Royal's replacement built? · **references:** Grey Street / Mosley Street · **answer:** Mosley Street · exact 1, F1 1.00 · judge: **incorrect**, Mosley Street is where the original theatre stood; the replacement was built on Grey Street.

### F1 of 0.5 or more, judge incorrect: 17

- **Q:** The UMC established and is affiliated with approximately how many colleges and universities in the U.S.? · **references:** around one hundred / one hundred / one hundred colleges and universities · **answer:** three hundred · exact 0, F1 0.50 · judge: **incorrect**, The answer three hundred is the number of overseas schools, not the approximately one hundred colleges and universities in the US.
- **Q:** How much windblown dust leaves the Sahara each year? · **references:** 182 million tons · **answer:** 42 million tons · exact 0, F1 0.67 · judge: **incorrect**, 42 million tons is a different figure from the 182 million tons in the reference.
- **Q:** Tumor antigens are complexed with MHC class I molecules in the same way as what antigens? · **references:** viral / viral antigens · **answer:** mammal antigens · exact 0, F1 0.50 · judge: **incorrect**, Mammal antigens is a different thing from the viral antigens the reference names.
- **Q:** On what street was the Theatre Royal's replacement built? · **references:** Grey Street / Mosley Street · **answer:** Mosley Street · exact 1, F1 1.00 · judge: **incorrect**, Mosley Street is where the original theatre stood; the replacement was built on Grey Street.
- **Q:** Who might be charged with accrediting teacher education programs? · **references:** State Board of Education / teacher's colleges · **answer:** teachers · exact 0, F1 0.67 · judge: **incorrect**, Teachers is not the State Board of Education or the teacher's colleges named in the references.
- **Q:** What type of Turing machine can be characterized by checking multiple possibilities at the same time? · **references:** non-deterministic / non-deterministic Turing machine · **answer:** turing · exact 0, F1 0.50 · judge: **incorrect**, The answer turing names the machine family but not the non-deterministic type the question asks for.
- **Q:** What book is revised after every General Conference? · **references:** The Book of Discipline · **answer:** The Book of Resolutions · exact 0, F1 0.67 · judge: **incorrect**, The Book of Resolutions is a different book; the revised one is The Book of Discipline.
- **Q:** Who has the power to initiate legislation within the European Union? · **references:** The European Commission · **answer:** the European Parliament · exact 0, F1 0.50 · judge: **incorrect**, The European Parliament co-decides laws, but the power to initiate legislation belongs to the European Commission.
- **Q:** What is the approximate condenser temperature in a turbine? · **references:** 30 °C · **answer:** 565 °C · exact 0, F1 0.50 · judge: **incorrect**, The answer gives the turbine entry temperature of 565 °C, not the condenser temperature of 30 °C.
- **Q:** In what episode does the Eleventh Doctor first acknowledge his number? · **references:** The Lodger / The Time of the Doctor · **answer:** The Doctor · exact 0, F1 0.50 · judge: **incorrect**, The answer gives The Doctor, the character, not an episode title as the references do.

### Contains a reference, judge incorrect: 14

- **Q:** On what street was the Theatre Royal's replacement built? · **references:** Grey Street / Mosley Street · **answer:** Mosley Street · exact 1, F1 1.00 · judge: **incorrect**, Mosley Street is where the original theatre stood; the replacement was built on Grey Street.
- **Q:** What is the name of a Time Lord that Doctor Who has fought? · **references:** The Master · **answer:** The Daleks' Master Plan · exact 0, F1 0.50 · judge: **incorrect**, The Daleks' Master Plan is a serial, not a Time Lord; the correct answer is The Master.
- **Q:** What was the name of the experiment that tested how life originated? · **references:** Chicago Pile-1 / Miller–Urey experiment · **answer:** the Chicago Pile-1 (the first self-sustained man-made nuclear reaction, part of the Manhattan Project) · exact 0, F1 0.31 · judge: **incorrect**, Chicago Pile-1 is a nuclear reaction experiment; the answer names a different experiment than the Miller-Urey experiment.
- **Q:** What country is this statistic for? · **references:** United States · **answer:** The statistic for: 9.6% of students in the United States, 9.6% of students in the United States, 9.6% of students in the United States, 9.6% of students · exact 0, F1 0.16 · judge: **incorrect**, Mentions the United States only inside a long run of repeated text, which counts as incorrect.
- **Q:**  When was the Single European Act made? · **references:** 1986 · **answer:** The following are the main reasons why the Single European Act 1986 was created: 1. The European Union began with the establishment of a single, internal market in the Treaty of Rome 1957, which was signed · exact 0, F1 0.07 · judge: **incorrect**, The answer lists reasons for the Act and only repeats 1986 from its name, without giving the date as an answer.
- **Q:** What did Luther decide about the Catholic Church? · **references:** corrupt / corrupt in its ways · **answer:** Luther was a Christian who was corrupt in his life. He was a Christian who was corrupt in his life. He was a Christian who was corrupt in his life. · exact 0, F1 0.13 · judge: **incorrect**, The answer says Luther was corrupt in his life, not that he judged the Catholic Church corrupt, and repeats itself.
- **Q:** How is winter weather in Jacksonville described as? · **references:** mild / mild and sunny / mild and sunny. · **answer:** Jacksonville has a humid subtropical climate (Köppen Cfa), with mild weather during summers. · exact 0, F1 0.15 · judge: **incorrect**, The answer says mild weather in summers, the wrong season, and does not describe winter as mild.
- **Q:** Site conditions, local regulations, economies of scale and the availability of skilled tradespeople all affect what? · **references:** Cost of construction · **answer:** Site conditions, local regulations, economies of scale, and cost of construction are all factors that affect the availability of skilled tradespeople. · exact 0, F1 0.26 · judge: **incorrect**, The answer reverses the relation and says the factors affect skilled tradespeople availability, not the cost of construction.
- **Q:** What was the number of 17 interceptions that Peyton Manning had by end of the year? · **references:** 17 / career-low 67.9 passer rating, / nine · **answer:** The number of 17 interceptions that Peyton Manning had by end of the year was 1, 967 yards, 106.9. · exact 0, F1 0.11 · judge: **incorrect**, The answer gives 1,967 yards and a rating of 106.9 and never addresses the 17 interceptions as the answer.
- **Q:** What group was responsible for causing more violence in Wittenberg? · **references:** Augustinian friars / Zwickau prophets · **answer:** The following are the words of the author of the book "The Zwickau prophets": "...The Zwickau prophets were a revolt of the magistracy, and they were not responsible for · exact 0, F1 0.17 · judge: **incorrect**, The answer names the Zwickau prophets but then says they were not responsible, which contradicts the reference and is garbled.

## Graders against hand labels

60 answers labeled by hand (26 correct, 8 partial, 26 incorrect), the same number from each exact-match group, so disagreements are over-represented next to the full set.

| Grader | Graded | Correct or not: same as hand | kappa | Three verdicts: same as hand | kappa |
|---|---|---|---|---|---|
| exact match | 60 | 76.7% | 0.49 | - | - |
| F1 of 0.5 or more | 60 | 80.0% | 0.59 | - | - |
| contains | 60 | 90.0% | 0.80 | - | - |
| claude-code-haiku | 60 | 93.3% | 0.86 | 91.7% | 0.86 |
| claude-code-opus | 60 | 100.0% | 1.00 | 96.7% | 0.94 |

Correct or not, same as hand, by group:

| Group | Labeled | exact match | F1 of 0.5 or more | contains | claude-code-haiku | claude-code-opus |
|---|---|---|---|---|---|---|
| qa_sft_keep · contains | 6 | 16.7% | 33.3% | 83.3% | 66.7% | 100.0% |
| qa_sft_keep · no overlap | 3 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| qa_sft_keep · overlap | 3 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| qa_sft_read_bm25 · contains | 12 | 33.3% | 50.0% | 66.7% | 83.3% | 100.0% |
| qa_sft_read_bm25 · exact | 12 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| qa_sft_read_bm25 · no overlap | 12 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| qa_sft_read_bm25 · overlap | 12 | 91.7% | 83.3% | 91.7% | 100.0% | 100.0% |

## Known biases, on the hand-labeled answers

| Judge | Verdict changes with the answer before the references | Verdict changes on a second identical call | Says correct where the hand label is not: up to 3 words | more than 3 words |
|---|---|---|---|---|
| claude-code-haiku | 1.7% | 3.3% | 0.0% of 16 | 0.0% of 18 |
| claude-code-opus | - | - | 0.0% of 16 | 0.0% of 18 |

`claude-code-haiku`, `claude-code-opus`: graded outside the API, with no token counts.
