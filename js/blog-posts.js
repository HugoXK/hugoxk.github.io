/* ============================================================
   Ke Xu's blog — POST MANIFEST + comment config
   ------------------------------------------------------------
   To publish a post:
     1. Write it in Markdown:  blog/posts/<slug>.md
     2. Add an entry to BLOG_POSTS below.
        (slug: lowercase letters, digits and dashes only;
         the list is sorted by date automatically)

   Entry format:
     {
       slug: "my-post",
       title: "My Post",
       date: "2026-09-10",
       summary: "One-line summary shown in the list.",
       tags: ["RSI", "agents"]
     }

   Comments (giscus, backed by GitHub Discussions):
     1. Enable Discussions on HugoXK/hugoxk.github.io and create
        a category for the blog (e.g. "Announcements").
     2. Install the giscus app on the repo:
        https://github.com/apps/giscus
     3. Visit https://giscus.app, fill in the repo, then copy
        data-repo-id and data-category-id into BLOG_GISCUS.
   ============================================================ */

var BLOG_POSTS = [
  {
    slug: "openclaw", date: "2026-01-31", sourceDate: "2026-01-29",
    titleZh: "OpenClaw 把助手放进了聊天列表", title: "OpenClaw moved into the chat list",
    summaryZh: "从 WhatsApp Relay 到 OpenClaw，最打动我的功能是能接着上次说。", summary: "The appeal of an assistant I can text again tomorrow.",
    bodyZh: `Peter Steinberger 在介绍 OpenClaw 的文章里写，这个项目最早只是他花一个周末做的 WhatsApp Relay。现在它可以跑在自己的电脑或服务器上，人还是在 WhatsApp、Telegram、Discord 这些熟悉的地方发消息。

我觉得那个周末的版本已经抓住了最好的部分。比如去机场的路上，朋友发来一句「我也到上海了」。我随手转给助手，问它今晚能不能挤出时间吃饭。到行李转盘旁，朋友又说自己在虹桥。这个时候，我只想接着发一句「那改到虹桥附近呢」。

这第二句话是我愿不愿意一直用它的关键。它得记得我们在约谁，还得明白上一条只是商量，别见到空档就替我把饭局定了。

所以我对「助手跑在自己的机器上」这件事只赞成了一半。机器是我的，模型调用可能还在远端。我更想在对话里看清楚，它刚才把哪段聊天发给了谁，又替我做了哪一步。`,
    body: `Peter Steinberger says OpenClaw began as a weekend WhatsApp relay. Today the agent can run on your laptop or a server you choose, while you reach it through WhatsApp, Telegram or Discord.

I think the weekend version already had the best idea. Imagine a friend texts me on the way to the airport. She’s in Shanghai too. I forward the message to my assistant and ask if I have time for dinner. At baggage claim she adds that she’s near Hongqiao. All I want to type is “What about somewhere near Hongqiao then?”

That second message is the test. The assistant has to remember who dinner is with and understand that we’re still talking it over. An opening on my calendar is hardly permission to book a table.

Hosting it myself only answers part of my privacy question. The model might still run elsewhere. In that same thread I want to see what left my machine and what the assistant actually did.`,
    source: "Peter Steinberger · Introducing OpenClaw", url: "https://openclaw.ai/blog/introducing-openclaw"
  },
  {
    slug: "parallel-compiler", date: "2026-02-07", sourceDate: "2026-02-05",
    titleZh: "Claude 写的编译器，最精彩的一段是 GCC 出场", title: "My favorite part of Claude’s compiler was GCC",
    summaryZh: "内核启动不了，所有人都去查同一个 bug。Carlini 换了个问法。", summary: "How a single failure became several independent investigations.",
    bodyZh: `一群 Claude 用 Rust 写了个 C 编译器，能把 Linux 内核编出来，还能启动。读 Nicholas Carlini 的文章，读到一半我才意识到，「还能启动」这四个字，差点让前面的并行分工全失效。

编译器还很粗糙的时候，测试套件一片红，大家各领一道题就好。等到只剩下「内核启动不了」，几个智能体顺着同一条线索查下去，很可能各写了一遍同样的补丁。

Carlini 找来 GCC 编译大部分文件，剩下一小撮交给新编译器。内核如果能启动，这一撮的嫌疑就小了。换一撮再试。原先所有人共用的一个失败信号，现在每次都能排除掉一部分可能性。

我以前看多智能体系统，会先去看任务怎么派、彼此怎么通信。这个例子里，即使调度器原封不动，只改测试的方式，也能凭空多出一批值得分头做的事。**一个好测试能替团队分工。** 这是整篇文章里我最想带走的一点。`,
    body: `A team of Claudes wrote a C compiler in Rust that could build a Linux kernel that boots. Halfway through Nicholas Carlini’s account I realized how much trouble those last two words caused.

Early on, the test suite was full of failures. Everyone could take a different one. Once the symptom was “Linux won’t boot,” several agents could follow the same lead and independently write the same patch.

Carlini brought in GCC to compile most files, leaving a small subset to the new compiler. A successful boot made that subset less suspicious. Try a different subset and the same test tells you something new.

My first instinct when reading about a multi-agent system is to look at scheduling and communication. Here you could leave the scheduler alone and create useful parallel work by changing the test. **A good test can divide the work for you.** That’s the part I’ll remember.`,
    source: "Nicholas Carlini · Building a C compiler with a team of parallel Claudes", url: "https://www.anthropic.com/research/building-c-compiler"
  },
  {
    slug: "seedance", date: "2026-02-15", sourceDate: "2026-02-12",
    titleZh: "Seedance 2.0 让我想起机场围栏外的长焦镜头", title: "Seedance 2.0 and a long lens at the airport fence",
    summaryZh: "一句「拍一架飞机降落」，到底漏掉了多少东西？", summary: "What gets lost when a camera move becomes a sentence?",
    bodyZh: `拍一架飞机落地，最有意思的几秒有时在接地之前。镜头一直追着驾驶舱，背景里的航站楼快速往后退，机头轻轻抬起，主轮离跑道还差一点点。写到这里我已经用了好几十个字，还是没交代清楚手里的镜头跟得有多紧。

这也是我喜欢 Seedance 2.0 这次更新的原因。字节在发布页里演示了怎么把不同素材分开交给模型。人物可以来自一张图，场景来自另一张，运镜和动作节奏可以参考一段视频。以前要靠一大段形容词沟通的事，现在可以指着三秒钟的画面说，就照这个速度跟。

我对那些剪得很快的演示反而有点保留。一个镜头只留半秒，机翼、发动机和起落架只要大致像那么回事，眼睛就过去了。给我一个从拉平到前轮落地的长镜头，我大概会把进度条来回拖好几遍。飞友这个群体，做视频模型评测应该相当讨人嫌。`,
    body: `My favorite seconds in a landing shot often come just before touchdown. The lens stays on the cockpit, the terminal races past, the nose rises a little and the main wheels hang just above the runway. I’ve spent a whole paragraph on it and you still don’t know how tightly I’m tracking the airplane.

That’s what I like about Seedance 2.0. ByteDance shows how to give the model separate references for a subject, a setting and the timing of a camera move. I can point to three seconds of footage and say, “Track it at that speed.”

I’m less persuaded by the fast cuts in a highlight reel. Half a second is quite forgiving of odd wings, engines and landing gear. Give me one continuous shot from the flare to the nose wheel touching down and I’ll scrub through it a few times. Plane spotters would make wonderfully annoying video model reviewers.`,
    source: "ByteDance Seed · Seedance 2.0", url: "https://seed.bytedance.com/en/blog/official-launch-of-seedance-2-0"
  },
  {
    slug: "autoresearch", date: "2026-03-10", sourceDate: "2026-03-08",
    titleZh: "Karpathy 那 89 次实验里，最划算的一刀", title: "The cheapest win in Karpathy’s 89 experiments",
    summaryZh: "把 batch 减半。五分钟这个限制，悄悄改变了什么叫好结果。", summary: "Halving the batch made sense on a five-minute clock.",
    bodyZh: `Karpathy 的 autoresearch 仓库里有份挺有趣的实验记录。智能体在一张 H100 上跑了 89 次实验，验证集上每字节所需的比特数从约 0.998 降到 0.977。这个指标越低越好。单次收益最大的一项改动，居然是把总 batch 从 524K 减到 262K。

看到这里很想顺手把自己的 batch 也除以二。先等等。每轮训练只给五分钟，小 batch 让优化器在闹钟响以前多走了几步。要是给足时间，把两个配置都训到接近收敛，谁赢还得另说。

我很赞成把时间卡死。做训练的人经常遇到一个很实际的约束，机器就能借到今晚，明天一早要交结果。在这个前提下，能把五分钟用得更好的设置当然值得留下。

但如果把这份记录写成「智能体发现了更好的训练配方」，我会在标题里把**五分钟**加回来。拿走这几个字，读者很可能花一整晚去验证一个原实验从来没回答过的问题。`,
    body: `An agent posted a run of 89 experiments on a single H100 in Karpathy’s autoresearch repository. Validation bits per byte fell from about 0.998 to 0.977. Lower is better. The biggest individual gain came from halving the total batch from 524K to 262K.

Tempting to divide my own batch by two. Except each run got five minutes. A smaller batch let the optimizer take more steps before the bell. I have no idea which setting would win if both ran close to convergence.

I like the hard limit. Sometimes you have the machine for one night and owe somebody a result in the morning. Making better use of those minutes is a real achievement.

If I were editing a headline about the agent finding a better training recipe, I’d insist on putting **five minutes** back in. Leave it out and somebody could spend a night investigating a question the experiment never asked.`,
    source: "karpathy/autoresearch · Session report #32", url: "https://github.com/karpathy/autoresearch/discussions/32"
  },
  {
    slug: "hyperagents", date: "2026-03-22", sourceDate: "2026-03-19",
    titleZh: "读 Hyperagents，先把上次的答案拿走", title: "Reading Hyperagents with an empty notebook",
    summaryZh: "一个会改进自己的智能体，换个领域还能带走什么？", summary: "Which improvements survive a change of subject?",
    bodyZh: `「下次记得检查闰年」是一条有用的经验。「修完一个边界条件，顺手找个相邻但答案应该不同的输入」也是。两条都能帮我修好日期解析器，只有后一条可能在写队列的时候派上用场。

我读《Hyperagents》时，脑子里一直是这两个例子。作者把负责解题的智能体和负责修改它的智能体放进同一个可编辑的程序。连下一轮怎么挑候选、怎么记成绩，都有机会被改写。论文里让我信服的一点，是作者还去看了这些改动换个领域有没有用，报告了记忆和表现追踪等方面的迁移效果。

我愿意把「改进的方法也能被改进」叫作递归。但一条不断向上的成绩曲线，单独拿出来很难告诉我递归发生在哪一层。

假如只能多看一组实验，我想把旧题答案、成功案例和项目笔记全拿走，留下改过的搜索程序，跟原版各领一笔相同的预算去做新题。即使最后分数差不多，改过的版本要是能早点放弃一条走不通的路，我也会很感兴趣。毕竟它省下的钱还够试下一个想法。`,
    body: `“Check leap years next time” is a useful lesson. So is “When fixing a boundary case, find a neighboring input that should give a different answer.” Both help with a date parser. Only the second is likely to help me implement a queue.

I kept thinking of those two notes while reading Hyperagents. The task agent and the agent modifying it live in a single editable program. Even the machinery for choosing candidates and keeping score can change. I found the authors’ cross-domain results particularly persuasive, including improvements to memory and performance tracking.

I’m happy to call it recursive when the method of improvement can itself improve. A rising score alone tells me very little about which layer changed.

Given one extra experiment, I’d remove past solutions, worked examples and project notes. Keep the revised search code and give both versions the same budget on fresh problems. Even at similar final scores, I’d be interested if the new version abandoned dead ends earlier. That buys another idea.`,
    source: "Zhang et al. · Hyperagents", url: "https://arxiv.org/abs/2603.19461v1"
  },
  {
    slug: "images", date: "2026-04-23", sourceDate: "2026-04-21",
    titleZh: "当 AI 终于能把字写对，我开始担心图例了", title: "When the lettering gets good, check the legend",
    summaryZh: "ChatGPT Images 2.0 和一张看上去很像真的航线图。", summary: "What I’d ask of a route map made with ChatGPT Images 2.0.",
    bodyZh: `以前看到一张 AI 画的机场大屏，认出它最简单的办法就是放大看字。OpenAI 在 Images 2.0 的系统卡里专门提到密集文字的改进。开启思考模式后，系统还可以先搜索资料，再生成图片。

想象一下，让它画一张从上海出发的国际航线图。地名都对，航司标志很漂亮，巴黎旁边还标了每周班次。我会先去翻图例。虚线是季节性航线、已经宣布但没开飞的航线，还是需要中转？一条线的画法决定了我能不能真的买到这张票。

我很喜欢能直接用自然语言把一个想法画出来。可一旦图里有数据，最好能让我点开那条线，看见生成它的那一行记录。下个月航季一换，我想改动一个班次，顺便知道哪些线也要跟着变。

字写得越像真的，我越想要那张朴素的原始表格。`,
    body: `I used to spot a generated airport departure board by zooming in on the lettering. OpenAI calls out dense text in the Images 2.0 system card. Thinking mode can also look things up before drawing.

Imagine asking for a map of international flights out of Shanghai. The cities are spelled correctly, the airline logos are lovely and Paris even has a weekly frequency. I’d go straight to the legend. Does a dashed route mean seasonal service, a connection, or a flight announced but yet to start? That little line determines whether I can buy a ticket.

I love being able to sketch an idea in ordinary language. Once the picture carries data, I want to click a route and see the row behind it. When the season changes, I want to edit one frequency and know which lines should move.

The better the lettering gets, the more I want the plain old table.`,
    source: "OpenAI · ChatGPT Images 2.0 System Card", url: "https://deploymentsafety.openai.com/chatgpt-images-2-0"
  },
  {
    slug: "deepseek-v4", date: "2026-04-28", sourceDate: "2026-04-24",
    titleZh: "DeepSeek V4 的一百万，和我更关心的 10%", title: "DeepSeek V4’s million tokens and the other number",
    summaryZh: "上下文很长的时候，显存里还放得下几个同时工作的智能体？", summary: "The KV cache figure matters when several agents share a machine.",
    bodyZh: `DeepSeek V4 的 Pro 和 Flash 都支持一百万 token 的上下文。技术报告里有两个数字值得一起看。在一百万 token 的设定下，团队给出的 V4-Pro 单 token 推理计算量约为 V3.2 的 27%，KV 缓存占用约为它的 10%。两个比例说的是不同的东西。

编程智能体打开仓库，读源码、跑测试、再读一屏日志。好几个任务同时跑，前面读过的那一大截内容都要占地方。KV 缓存里放着模型后续生成时可以复用的中间结果。它小一点，同一批机器就有机会多留几个活跃会话。

当然，把 10% 直接换算成「并发十倍」就太乐观了。模型权重还在，计算和带宽也有各自的上限，真实请求里还有许多短对话。

我愿意多留的上下文是修复之前那次失败的测试，尤其是它当时为什么失败。至于同一段安装日志刷过十遍，给我一千万 token，我也想删掉九遍。`,
    body: `Both DeepSeek V4 models support a million tokens. At that length the team reports that V4-Pro uses about 27% of V3.2’s compute per generated token and 10% of its KV cache. Those figures answer different questions.

A coding agent reads source, runs tests and takes in another screen of logs. Run several jobs together and all those prefixes compete for memory. The KV cache holds intermediate results the model can reuse as it generates. A smaller cache gives a server room to keep more sessions alive.

Ten times the concurrency would be quite a leap from that number. Weights still occupy memory, compute and bandwidth have ceilings, and real traffic includes plenty of short requests.

What I’d keep with the extra room is the test that failed before the fix and the evidence of why. If an installation log appeared ten times, I’d still delete nine copies, even with ten million tokens.`,
    source: "DeepSeek · DeepSeek-V4 technical report", url: "https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro"
  },
  {
    slug: "antigravity", date: "2026-05-22", sourceDate: "2026-05-19",
    titleZh: "Google I/O 之后，我想给智能体的收件箱排个序", title: "An inbox for Antigravity",
    summaryZh: "三个任务都做完了，哪一条消息值得打断我？", summary: "Three tasks finish at once. Which one deserves an interruption?",
    bodyZh: `今年 Google I/O，Antigravity 2.0 有了独立的桌面应用。可以同时派几个智能体干活，任务里还能临时分出子任务，也可以把活儿排到晚上自动跑。Google 还把同一套运行框架做成了 SDK。

我倒很想看看第二天早上打开它的样子。

假设昨晚留了三件事。文档里一百多个过期链接都换好了。一个很难复现的 bug 找到了触发条件，却还没修。第三个任务给数据库加了字段，有两种办法处理旧数据，等我拿主意。按完成度排，第一件事最漂亮。按我愿意花时间的顺序，恰好倒过来。

以前用编辑器，光标在哪儿，注意力就在哪儿。现在我更希望打开桌面先看到那个等我决定的问题，旁边摆好两种方案各自会影响的几条旧记录。至于换链接的那位，做得很好，周五汇总时再告诉我就行。`,
    body: `Google introduced a standalone Antigravity 2.0 desktop app at I/O. It can run agents in parallel, spin off subagents and schedule work for later. Google also put the underlying harness in an SDK.

I’d love to see the app the morning after.

Suppose I left three jobs running overnight. A hundred dead links have been fixed. An elusive bug now has a reproducer but no fix. A database change needs a decision on two ways of handling old records. The first job looks best by completion rate. My order of attention is exactly the reverse.

In an editor my attention follows the cursor. On this desktop I want the pending decision first, with a few old records showing what each option would do. The agent that fixed the links did excellent work. It can tell me on Friday.`,
    source: "Google · I/O 2026 developer highlights", url: "https://blog.google/innovation-and-ai/technology/developers-tools/google-io-2026-developer-highlights/"
  },
  {
    slug: "stripe-migration", date: "2026-06-12", sourceDate: "2026-06-09",
    titleZh: "Stripe 的一天，能换算成两个月吗？", title: "One day at Stripe, two months on paper",
    summaryZh: "Fable 5 的迁移案例很有说服力。把它换算成人效之前，我还有几个问题。", summary: "The Fable 5 migration is impressive. The denominator deserves a closer look.",
    bodyZh: `Anthropic 发布 Claude Fable 5 时，引用了 Stripe 的一次早期测试。在一个五千万行规模的 Ruby 代码库里，模型一天完成了一次全库迁移。Stripe 估计，一个团队手工做要花两个多月。

有两个地方太容易读快了。五千万行是仓库的大小。文章没说模型重写了五千万行。两个月是团队的估计。也没有另一组人从同一个提交出发，真的花了两个月把这件事再做一遍。

即便如此，我还是觉得这个案例很有分量。一次接口迁移，最常见的调用方式往往一条脚本就能改掉。让人头疼的是那些只出现一两次的写法。写通用规则不划算，挨个找又怕漏，还要弄懂当年为什么这么写。这些地方恰好适合让编程智能体逐处读上下文。

比起再给我一个提速倍数，我更想看迁移后第一周的记录。哪几处需要人返工？哪个调用方直到上线以后才暴露问题？这些答案会直接影响我敢把下一次迁移交给它多少。`,
    body: `Anthropic’s Fable 5 announcement quotes an early Stripe test. The model completed a codebase-wide migration in a day in a Ruby repository of 50 million lines. Stripe estimated that a team doing it by hand would take over two months.

Two details are easy to skim past. Fifty million lines describes the repository. It tells us little about the size of the diff. Two months is an estimate. There was no second team checking out the same commit and spending two months on a control run.

Even so, this is a compelling use case. A script can often handle the common API call. The awkward part is a pattern used twice, too rare to justify a general rule and too easy to miss by hand. A coding agent can afford to read the surrounding code at each site.

I’d love to see the first week after migration. What did people rework? Which callers broke only in production? That would tell me how much of the next migration I’d hand over.`,
    source: "Anthropic · Claude Fable 5 and Claude Mythos 5", url: "https://www.anthropic.com/news/claude-fable-5-mythos-5"
  },
  {
    slug: "scientific-software", date: "2026-07-31", sourceDate: "2026-07-28",
    titleZh: "新旧程序画出了同一张图，然后呢？", title: "The plots match. Can we retire the old code?",
    summaryZh: "OpenAI 的八个科学计算案例里，我最喜欢那些事先知道答案的小实验。", summary: "A tiny dataset can tell us something two matching programs can’t.",
    bodyZh: `OpenAI 这份科学计算报告里，八个项目有五个只用了 Codex，另外三个同时用了 Claude Code。作者把几种有效的验收办法列在一起，包括和旧工具逐项对照，以及自己造一组事先知道答案的数据。

这两种做法看起来差不多，我会尽量都做。它们管的事差得很远。

比如一个程序要算一组观测的平均值。输入是 8 和一个空格。旧程序把空格补成零，结果是 4。智能体读了旧实现，很忠实地移植到新语言，也给出 4。两边对得严丝合缝。直到研究者说，空格表示那天根本没测。

这时候一个 8、一个空格和一句「没测的日子不进分母」，就比几万行历史数据更管用。旧程序留下了当时的做法，研究者才知道实验原本想问什么。

如果让我给一篇论文的代码仓库多留一样东西，我会留这么一小份数据，连同为什么答案应该是 8。几年后有人重写工具时，至少还有机会发现我们曾经算错过。`,
    body: `Five of the eight projects in OpenAI’s scientific computing report used Codex alone. Three used Claude Code as well. Among the validation methods were matching an existing tool and testing on synthetic data with a known answer.

I’d try to do both. They catch surprisingly different mistakes.

Suppose a program averages two entries, an 8 and a blank. The old code fills the blank with zero and returns 4. An agent faithfully ports that behavior and gets 4 too. Perfect agreement. Then the researcher mentions that a blank means nobody took a measurement that day.

An 8, a blank and the sentence “Unobserved days stay out of the denominator” can do more here than thousands of rows of historical data. The old program records what people actually did. The scientist remembers the question they meant to ask.

If I could leave one more thing in a paper’s repository, it would be that tiny dataset and the reason the answer should be 8. Someone rewriting the tool years later might still catch our mistake.`,
    source: "OpenAI · Scientific computing with agentic AI", url: "https://openai.com/index/scientific-computing-agentic-ai/"
  },
  {
    slug: "flash", date: "2026-08-17", sourceDate: "2026-08-13",
    titleZh: "Gemini 3.7 Flash 来了，3.6 才用了三周", title: "Three weeks between Flash releases",
    summaryZh: "模型换得比评测快，手上这张排行榜还值多少钱？", summary: "What I’d keep when the model changes faster than the evaluation.",
    bodyZh: `Google 在发布 Gemini 3.7 Flash 的第一段就提醒大家，离 3.6 发布只过了三周。另一条容易漏掉的消息在脚注里。每百万输入 token 0.75 美元、输出 3.75 美元，是到年底的优惠价。按发布时列出的计划，明年两项都翻倍。

如果今天有个新产品，用这个价格算下来刚好有利润，我大概会先把表格里的单价乘二，再决定要不要上线。三周后也许又有更便宜的选择，前提是你能放心地换过去。

所以我会把升级模型的时间花在几段特别无聊的旧对话上。比如用户说「先别发」，下一轮又说「把第二段改短一点」。老版本知道改完继续等，新版本会不会直接发出去？这种题不太可能出现在通用榜单里，却足够让我退回旧版本。

模型越换越快，几个月前那句「先别发」反而越来越值钱。`,
    body: `Google opens the Gemini 3.7 Flash post by noting that 3.6 came out three weeks ago. Another detail is in a footnote. The introductory rates of $0.75 per million input tokens and $3.75 per million output tokens run through December. The announced January rates double both.

If a product just breaks even today, I’d double those cells in the spreadsheet before launching. A cheaper model might turn up in another three weeks, assuming I can switch safely.

I’d spend my upgrade time replaying a few boring conversations. A user says “Don’t send it yet,” then “Shorten the second paragraph.” The old version edits and waits. Does the new one hit send? That’s a perfectly good reason to revert an upgrade and a pretty obscure item for a general leaderboard.

The faster the releases come, the more valuable that old “don’t send” becomes.`,
    source: "Google · Introducing Gemini 3.7 Flash", url: "https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-3-7-flash/"
  },
  {
    slug: "astra", date: "2026-09-08", sourceDate: "2026-09-03",
    titleZh: "GPT-6 Astra 的四十分钟，我能走开多久？", title: "How much of Astra’s forty minutes is mine?",
    summaryZh: "用电脑的智能体有两只钟。一只在机器上，一只在等它的人手里。", summary: "A desktop benchmark measures elapsed time. I also want to count interruptions.",
    bodyZh: `OpenAI 给 GPT-6 Astra 列了一组 OSWorld 2.0 的延迟模拟结果。按部分得分口径，Astra 在约 40 分钟时拿到 72.6%，GPT-5.6 Sol 在约 75 分钟时拿到 65.7%。先说清楚，这里的 72.6% 不能直接读成每一百件事有七十二件从头到尾办妥了。

四十分钟刚好够我出去跑个步。问题是我敢不敢走。

假设我要整理一年的差旅发票。助手用十分钟就找齐了，接下来每隔五分钟问一次，这两张是不是重复了，这一笔算哪次出差，这个文件夹能不能建。另一位花满一个小时，把没把握的七笔一次性列出来，等我回来一起核对。我选后者。

有些确认当然不能省，比如最后按下提交。可很多确认其实可以攒到一起问。只要能把中间那段时间完整地还给我，我愿意接受任务结束得晚一点。`,
    body: `In OpenAI’s OSWorld 2.0 latency simulation, GPT-6 Astra scored 72.6% at about 40 minutes per task. GPT-5.6 Sol scored 65.7% at about 75 minutes. These are partial-credit scores. Reading 72.6% as 72 jobs finished end to end out of every hundred would be a mistake.

Forty minutes is just enough time for a run. Can I leave?

Imagine an assistant finds a year’s travel receipts in ten minutes. Every five minutes after that it asks about a duplicate, a trip or a folder. A second assistant takes an hour and leaves seven uncertain items in one list for me to review when I get back. I’d take the second one.

I want a say before anything gets submitted. Most of the other questions could wait for each other. I’d happily trade a later finish for an uninterrupted stretch of time.`,
    source: "OpenAI · GPT-6 Astra", url: "https://openai.com/index/gpt-6-astra/"
  },
  {
    slug: "genie", date: "2026-10-30", sourceDate: "2026-10-27",
    titleZh: "在 Genie 4 里，我想回头看一眼", title: "The first thing I’d do in Genie 4 is turn around",
    summaryZh: "从登机口走到咖啡店，再原路返回。停机坪上还是刚才那架飞机吗？", summary: "A walk to the coffee shop and back makes a useful test of a simulated world.",
    bodyZh: `DeepMind 发布 Genie 4，把环境声、对话和画面放进同一个实时模拟里。演示里很容易一路跟着镜头往前走。我看完最想试的动作是回头。

给我一座航站楼吧。登机口外停着一架飞机，行李车刚开到机腹下。我记下机尾的注册号，走到拐角买杯咖啡，再沿原路回来。

如果连注册号都换了，我会有点出戏。可如果飞机、行李车、地勤人员还像一张照片一样纹丝不动，我也会觉得哪里不对。飞机应该还在，行李应该已经装进去一些了。一个世界得同时记得什么该留下，什么该继续发生。

团队在文末写到，模拟时间拉长、反复编辑或在场景里走动时，细节和物体的持续性仍会出问题。我喜欢他们把这一段写出来。至少下一次看演示，我知道自己在等哪个镜头了。`,
    body: `DeepMind’s Genie 4 brings ambient sound, dialogue and visuals into a real-time simulation. The demos make it easy to keep moving forward. The first thing I want to do is turn around.

Give me an airport terminal. A baggage cart has just pulled up to the airplane outside my gate. I note the registration on the tail, go around the corner for coffee and come back the same way.

A different registration would break the illusion. So would finding the airplane, the cart and the ground crew frozen exactly as I left them. The airplane should still be there. Some bags should have made it into the hold. A world has to remember what stays put and what keeps happening.

DeepMind acknowledges that details and object permanence can drift over longer sessions, edits and navigation. I’m glad they included that paragraph. Now I know which shot I want to see next.`,
    source: "Google DeepMind · Genie 4", url: "https://deepmind.google/blog/genie-4-a-new-generation-of-world-simulation/"
  },
  {
    slug: "jagged-frontier", date: "2026-11-20", sourceDate: "2026-11-18",
    titleZh: "同样两小时的活，哪一种能交给 AI？", title: "Which two hours can I hand off?",
    summaryZh: "OpenAI 的内部数据里，监控训练和发起训练差了 44 个百分点。", summary: "A 44-point gap between monitoring a training run and starting one.",
    bodyZh: `在 OpenAI 这份研究自动化报告里，我来回看了好几次两个动词。监控训练，智能体独立完成的比例是 79%。发起训练，35%。

乍看挺奇怪。盯一条曲线可能要盯一下午，启动训练的命令说不定按一下回车就行。但要是把光标放在回车键前面，很多没写进命令行的事就冒出来了。上次为什么停？这次改的是哪一个变量？机器只剩半天，跑到一半要让给别人怎么办？

这是我对差距的一种解释。报告没有把这些因素逐个分开验证。监控和启动两类任务的难度分布也可能本来就不同。

另一组更容易上标题的数字，是按人类预计耗时分组后，两到四小时这档的成功率从三月的 23% 到十月的 46%。这个进步很大。可如果有人把它概括成「两到四小时的研究工作已经能交出去一半」，我会请他把那两个动词放回去。明天我要安排工作，还是得知道手上究竟是哪一种两小时。`,
    body: `I kept returning to two verbs in OpenAI’s research automation report. Agents independently succeeded at monitoring training runs 79% of the time. Launching them came in at 35%.

That feels odd. Watching a curve can take an afternoon. Launching a run might take one keystroke. Pause just before hitting Return, though, and all the context missing from the command comes into view. Why did the last run stop? Which variable are we changing? Who needs these machines in six hours?

That’s one interpretation. The report doesn’t isolate those factors. The tasks in the two groups could differ in difficulty to begin with.

Another cut of the data makes a striking headline. For tasks estimated at two to four human hours, success rose from 23% in March to 46% in October. That’s a substantial gain. Before telling a research team it can delegate half its two-hour jobs, I’d put the verbs back in. Tomorrow morning I still need to know which two hours I have.`,
    source: "OpenAI · Research acceleration: The jagged frontier", url: "https://openai.com/index/research-acceleration-jagged-frontier/"
  },
  {
    slug: "first-job", date: "2026-12-03", sourceDate: "2026-11-23",
    titleZh: "如果第一份工作里的小事都交给了 AI", title: "Who gets the small jobs?",
    summaryZh: "读 Anthropic 对 58 家企业的访谈，想到那些没有出现在招聘网站上的岗位。", summary: "What happens to the people who would have learned by doing them?",
    bodyZh: `年底读到 Anthropic 的《Working with AI》。研究团队对 58 家美国企业客户做了 66 次访谈。受访者很少提到 AI 直接导致的美国本土裁员，却有不少人说少招了人，外包也用得少了。

这份材料不适合拿来算整个行业少了多少岗位。愿意买 Claude、又愿意接受访谈的企业，本身就经过了两次筛选。但它提醒了我一件事。一份没有发出来的招聘启事，永远不会出现在裁员新闻里。

我有点舍不得那些最适合交给智能体的小活。修一个不太要紧的 bug，得先把项目跑起来，找到谁写过这段代码，学会怎么复现，再等一个人耐心地说，你这样改会影响另外两个地方。对熟手来说，这些步骤确实很慢。对刚入行的人来说，这可能是第一次看清整个系统的机会。

我仍然愿意把重复劳动交给 AI。只是如果有一天带新人，我想把选方案、看失败日志、向同事解释为什么敢合并的机会留给他。哪怕智能体已经写出了正确的补丁，也值得花半个小时，听一个人把它讲明白。`,
    body: `Anthropic conducted 66 interviews with 58 US enterprise customers for Working with AI. Interviewees described few domestic layoffs directly driven by AI. Many spoke of hiring fewer people and using fewer contractors.

I wouldn’t use this sample to estimate jobs lost across an economy. Buying Claude and agreeing to an interview are already two filters. Still, a job listing that never went up will never make a layoff headline.

I’m oddly attached to the little jobs that agents can take over. Fixing a minor bug means getting the project running, finding the person who wrote the code, reproducing the failure and waiting for a patient reviewer to explain the two other places your patch will affect. Slow work for an experienced engineer. Possibly a newcomer’s first look at the whole system.

I’m happy to delegate repetitive work. If I mentor someone, though, I’d like them to choose between fixes, read the failure logs and explain to a colleague why the patch is safe to merge. Even with a correct patch in hand, I’d spend half an hour listening to someone explain it.`,
    source: "Anthropic · Working with AI", url: "https://www.anthropic.com/research/working-with-ai"
  }
];

var BLOG_GISCUS = {
  repo: "HugoXK/hugoxk.github.io",
  repoId: "",            // [TODO] fill from https://giscus.app
  category: "Announcements",
  categoryId: ""         // [TODO] fill from https://giscus.app
};
