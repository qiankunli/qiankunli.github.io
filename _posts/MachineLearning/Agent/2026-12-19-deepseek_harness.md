---

layout: post
title: deepseek harness
category: 技术
tags: MachineLearning
keywords: deepseek harness

---


## 简介（未整理）

1. 一切皆插件（Everything is a Plugin）。模型适配器是插件，工具注册表是插件，会话日志是插件，连 Agent 主循环本身也是插件（dsh-agent-loop），每一个都可以在配置里被替换。
2. 会话日志是唯一事实源。任何进入模型请求的内容，都必须能从会话日志里重建出来(Model-visible means logged.
)。重启、回放、fork、压缩，全部从日志中派生。
3. 能力可以整体替换（capability seam）。每种能力拆成服务定义 、服务提供者 、消费者三个角色，服务定义规定接口长什么样，服务提供者负责真正实现，消费者不关心背后是谁在提供。


## 架构
dsh 的仓库是一个 pnpm monorepo
```
packages:
  - vendor/*               # 源码内置的 Cordis 框架及其基础库
  - packages/*/*           # 所有能力包：packages/<group>/<pkg>，统一命名 @deepseek-ai/dsh-<pkg>
  - native                 # The Landlock launcher is developed with its harness consumers but keeps its native build and publication scripts under native/system.
        /system            # Linux Landlock 启动器等原生能力
            /packages/*
  # Product assemblies over the package tier; apps/cli owns the `dsh` bin.
  - apps/*                 # 产品装配：cli（dsh 命令）、web、desktop、desktop-host
  # Private package owning repository-level benchmark dependencies.
  - benchmarks             # 性能门禁
  - website                # 文档站（VitePress）
  # Deploy root of the single-exe build: a pure dependency manifest whose
  # closure is what the exe bundles and what the Python runtime distributes.
  - python/sdk-runtime     # Python SDK 运行时：打包好的 dsh CLI
```

对应到架构上，dsh 自下而上分五层，上层构建在下层之上（代码中：装配层、能力层、内核层都在 packages 包下）。

| 分层 | 位置 | 包含什么 |
| --- | --- | --- |
| 产品层 | `apps/*`、`python/sdk` | 用户直接用到的形态：命令行（`apps/cli`，即 `dsh` 命令）、Web 界面、桌面应用、Python SDK |
| 装配层 | `packages/bundle/*` | base · web-app · headless · sdk-app · acp-app；profile = 若干 bundle 叠加 + 用户自己的 `cordis.patch.yml` |
| 能力层 | `packages/<group>/*` | llm · shell · fs · lsp · web · skill · subagent · context · compaction · guard · sandbox · session · mcp · …… |
| 内核层 | `packages/core/*`、`packages/llm/llm` | session · system-prompt · tools · agent · agent-loop · scope，加上 llm |
| 框架层 | `vendor/*` | cordis（插件框架）· loader · include · hmr · schemastery |

## 一切皆插件

传统 Agent 框架的核心通常是一个写死的 ReAct 循环：
```
while (true) {
  messages = buildContext(history)        // ← 想加"当前时间"？在这里改
  reply    = await model.chat(messages)   // ← 想加重试、限流？在这里包
  if (!reply.toolCalls) break
  for (call of reply.toolCalls) {
    result = await runTool(call)          // ← 想加审批、超时？在这里插
    history.push(result)
  }
}
```

想增加一项能力，就得在主循环里塞一个入口：给 buildContext 加一个参数、在 runTool 外面套一层 if、或者继承 Agent 类重写某个方法。久之会出现以下问题：

1. 主循环越来越臃肿，每个新能力都要改它，改一次就要回归所有能力；
2. 能力之间互相耦合，审批逻辑要知道超时逻辑的存在，上下文注入要知道压缩逻辑的存在；
3. 模型到底看到了什么说不清，因为每个入口都可能在内存里偷偷改一下 messages，事后无从追溯。

dsh 把可替换能力拆成 Capability seam，每个 seam 有三种角色：Service Definition 声明接口，Service Provider 实现接口，Consumer 使用接口（通常是面向模型的工具）。官方实现只是某个接口后面的一个 provider，第三方实现可以并列放在同一个接口后面。

**DSH = Cordis（运行时框架）+ Session（状态模型）+ Agent Loop（执行模型）+ 各种能力与策略插件 + 产品入口**，Cordis 解决空间上的组合问题，Session 解决时间上的连续性问题，Agent Loop 负责推进整个系统的运行。
1. Cordis 维护一张运行时插件图，回答“当前系统由哪些能力组成”；负责：谁来执行，如何发现和组合实现。
2. Session （dsh-session）维护一份追加式事件流，回答“这次 Agent 工作实际发生了什么”。负责：发生过什么，当前处于什么状态，如何恢复。
3. Agent loop（dsh-agent-loop） 夹在中间，从插件图里拿模型、工具和提示词，再把执行过程写回事件流。负责：什么时候执行，执行完之后做什么。

DSH 启动时，并不是直接构造一个写死的 Agent 应用。它会先读取 Profile 和 Bundle，再叠加用户 Patch，由 Cordis Loader 把配置行挂载成插件实例。

dsh-agent-loop三层循环
1. kick() 连续处理多个 Turn
2. turn() 连续执行多个 Step，也就是经典 ReAct 循环
3. step() 同一次 Step 内的模型请求重试


```
// ReactLoopAgent.kick()
while (await this.turn()) {}
```

```
// ReactLoopAgent.turn()
async function turn() {
  session.append('turn/start')

  while (true) {
    // 准备上下文，允许插件干预
    decision = await preStep()
    if (decision.kind === 'reject') break
    session.append('step/start')
    // 执行一次模型请求及其工具调用
    turnEnds = await step(decision)
    session.append('step/end')
    // 准备结束时，给插件一次继续执行的机会
    if (turnEnds && inbox.nextStep.empty()) {
      await dispatch.serial('agent/turn-stopping')
    }
    if (turnEnds && inbox.nextStep.empty()) break
  }
  session.append('turn/end')
  return inbox.hasPending
}
```

```
async function step(decision) {
  while (true) {
    // 准备模型请求
    config = await prepareRequest()
    // 提交系统提示词、用户输入等
    session.append(...)
    // 从 Session 构建模型上下文
    messages = session.deriveMessages()
    // 调用模型，经过 llm/stream 扩展点
    reply = await consumeStream(llm.stream(messages))
    // 请求失败，询问插件如何处理
    if (reply.error) {
      action = await dispatch.waterfall('agent/request-error')
      if (action?.kind === 'retry') continue
      throw error
    }
    session.append('assistant/message', reply)
    if (!reply.toolCalls.length) return COMPLETED
    // 工具执行、审批、超时、结果记录
    result = await ctx.tools.execute(reply.toolCalls)
    return result.concluded ? COMPLETED : null
  }
}
```

DSH 虽然宣称 Everything is a Plugin，但它仍然明确约定了流程：
- 什么时候准备上下文。
- 什么时候调用模型。
- 什么时候允许重试。
- 什么时候执行工具。
- 什么时候判断 Turn 结束。

流程规定在什么时机、以什么输入、调用什么 key、如何消费返回结果，插件决定这个 key 对应的具体行为。Cordis 是一个通用的插件化应用框架，DSH 在这个框架上定义了一套面向 Agent 的流程、扩展点及其契约，并提供了一批默认实现。

## Cordis

Cordis 是 dsh 的 vendored 底层框架（vendor/ 目录），本身是独立项目，官方 docs/cordis-primer.md 用"五个思想"概括了它：
1. 插件 = 服务对象，插件是实现了 Service 的对象：`{ name, inject, apply(ctx) } `函数插件或 Service 子类，生命周期由 Cordis 挂载进当前上下文
2. 上下文 = 服务仓库，服务占据稳定的 ctx.<key>（如 ctx.tools、ctx.llm、ctx.sessions），**其他插件按 key 找服务**，而不是 import 具体实现。依赖倒置：解耦到名字，而非类型
3. inject 声明依赖，插件声明它需要哪些服务，没有就等待 ==> 加载顺序由依赖图决定，而非手动 boot 排序
4. 类型化事件，服务通过 TS 声明合并定义事件，用四种模式分发：emit / waterfall / parallel / serial
    1. emit：同步通知全部监听器，忽略返回值（状态变化通知）
    2. waterfall：监听器可通过 next() 包裹余下链路，可改写或短路（请求、模型流、工具中间件）
    2. parallel：并发执行并等待全部（彼此独立的异步观察者）
    3. serial：顺序执行，遇到第一个有效结果即停（有优先级的异步决策）
5. 注册 = 可逆效应， 所有注册通过 ctx.effect() / ctx.on() 完成，返回 disposer，重载（HMR）与卸载时逆序回滚。
    1. 为什么要"可逆"？ 因为 dsh 支持运行时热装热卸（Hot Module Replacement）。你正在跑一个 Web UI 会话，往配置里加了一个插件，不用重启，插件立刻生效；你删掉它，它注册的服务、监听、提示词片段、工具 schema 全部无痕消失。如果效应不可逆，热替换两三次之后运行时就会被残留状态污染——这正是普通插件系统（Node 的 require 缓存、Python 的 sys.modules）做不到热卸载的根本原因。

Cordis 论文把"动态组合"问题拆成两个正交维度
1. 时间可组合性（Temporal Composability）：组件被移除时，它的副作用能否被完全撤销？论文形式化为 *revertible effects*：每个上下文变换都携带一个逆操作，运行时跟踪它。
2. 空间可组合性（Spatial Composability）：组件之间的依赖能否声明式、响应式地管理？论文形式化为 *reactive coeffects*：上下文每次变化都会按组件的协效应规范通知它。

两个维度统一到一个 Context 类型，再组合出组件（Component）演算——这就是"插件系统"的完整编程范式。dsh 里 90+ 个 npm 包（@deepseek-ai/dsh-*）全部构建在这套演算之上。


一个运行中的 dsh 是一棵插件树，树的组装分三层（从上到下，越靠下越"私有"）：
1. Profile（配置档）：一个命名的组合，存放在 Harness 主目录。它列出自己堆叠的 bundles、安装的树外插件、以及用户自己的 cordis.patch.yml。官方内置两个模板：web（Web UI）和 headless（一次性任务）。
2. Bundle（插件包）：Cordis 配置行 + 代码的分发格式。每个 bundle 在 package.json 的 dsh 字段里声明自己：dsh.profile 列出 profile 的 bundles，dsh.bundle 指向 bundle 的 patch 文件。
3. Patch（补丁覆盖）：配置层。patch 按行 id 定位配置行，可以整行替换 config，也可以插入新行。

Loader 处理后的结果不是一个普通配置对象，而是一棵正在运行的插件树。配置行会决定插件名称、父子位置、参数、启停条件和 service 隔离域。配置变化后，相应插件实例可以重新配置、卸载或挂载。

```
# == @deepseek-ai/dsh-base
- id: llm
  name: '@deepseek-ai/dsh-llm'
- id: session
  name: '@deepseek-ai/dsh-session'
- id: agent-default-model
  name: '@deepseek-ai/dsh-agent-default-model'
  config:
    provider: deepseek-official
    model: deepseek-v4-flash
...
（共 490 行，每一行都可被 --patch 覆盖）
```
这就是"配置即代码、代码即配置"的终极形态。普通插件系统往往只解决“开发时怎么扩展”；DSH 更进一步，把部署时替换 Provider、隔离能力、切换模式也做成系统能力。调试 DSH 的启动问题，不能只看源码 import 图，更要看最终配置树，因为那才表示这台机器上实际挂载了什么。

插件之间通过两类扩展点协作：
1. 调用方法：声明依赖（`inject = ['tools', 'systemPrompt', …]`）后，调用依赖的服务声明：`ctx.<key>.method()`比如：`ctx.systemPrompt.context()`、`ctx.tools.register()`、`ctx.llm` 等；
2. 监听事件：主循环和各个服务在关键节点生产事件，插件用 ctx.on() 监听。

以time-context（给模型补当前时间）为例，它一行主循环都没改，只是挂了一个 agent/pre-step 监听器：

```ts
// packages/context/time-context/src/index.ts（简化）
ctx.on('agent/pre-step', async ({ agent, turn, step, signal }, next) => {
    const decision = await next()                    // 先让下游给出决定
    if (decision.kind === 'reject' || signal.aborted) 
        return decision
    if (/* 距上次注入不足 refreshIntervalMs */) 
        return decision
    return {
        ...decision,
        messages: [
        ...decision.messages,                        // 在本步要进入模型的消息末尾
        createUserMessage({                          // 追加一条带来源标记的 user 消息
            content: [{ type: 'text', text: `Time sampled while preparing turn ${turn}, step ${step}: ...` }],
            source: { kind: 'time-context', form: 'snapshot', sections: [...] },
        }),
        ],
    }
}, { prepend: true })
```

传统框架里，「加时间」、「加项目约定」都要改主循环的 buildContext。在 dsh 里，主循环只负责在固定时刻广播一次 agent/pre-step，谁想加料谁就挂一个监听器。主循环不知道、也不需要知道有哪些插件在场。

## 对比Pi

Pi 的调度对象主要是消息、模型请求和工具调用；DSH 在此基础上进一步将 Agent 实例及 Agent 间的交互纳入管理范围。
1. Pi以单 Agent 执行循环为中心的轻量级运行框架。
2. 以 Agent 执行循环为基础，向多 Agent 调度、任务协同和生命周期管理扩展的插件化运行框架。

多 Agent 调度机制
1. Pi通过 Extension 实现多 Agent 调度
    1. 传统的多 Agent 框架通常采用同步调用方式：`result = await subagent.run(task)`
2. DSH独立的 Subagent 调度子系统