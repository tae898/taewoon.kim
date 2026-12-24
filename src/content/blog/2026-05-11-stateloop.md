---
title: I co-founded Stateloop
subtitle: What can robots learn from people playing video games?
cover-img: /assets/img/posts/2026-05-11/robot-and-simulation.webp
tags: [robotics, reinforcement learning, simulation]
author: Taewoon Kim
---

I’ve started a company called Stateloop in Amsterdam. We’re working with game developers and players to turn recordings of people solving problems in video games into training data for robots.

Take a puzzle game where you can push boxes but can’t pull them. You’re one push away from getting a box onto its target. Do you push it?

I’d probably push it. Then I’d realize I’d blocked the only way to get to the other box.

What interests me is what happens when I restart the level. I walk right past the easy box, move the other one first, and come back. If you only watch my second attempt, it’s hard to tell why I took that detour.

In my research on reinforcement learning, I’ve spent a lot of time thinking about what an agent should remember from its own experience. At [Stateloop](https://stateloop.ai/), I want to see how much it can learn from someone else’s experience. A game lets us record what the player could see, which action they took, and how the world changed. We can keep the failed attempt, too.

A robot moving boxes in a room has to figure out how to grip them. Playing a puzzle game won’t teach it that. But can it learn to leave itself enough room to get to the next box? That’s the part I’m curious about.
