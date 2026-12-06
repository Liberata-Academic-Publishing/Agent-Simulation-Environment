"""Controlled dependency tests; keep ranking inputs fixed to isolate causes."""
from dataclasses import replace
import math
import random
import unittest
from unittest.mock import patch

from Agent import Agent
from config import SIM
from Environment import Environment
from History import History
from Paper import Paper
from RandomAgent import RandomAgent
from ReviewMarketplace import ReviewMarketplace, ReviewOffer
from ReviewSeller import ReviewSeller


class MarketDependencyTest(unittest.TestCase):
    def setUp(self):
        for name in ('all_papers', 'all_agents', 'training_supply_holdings'):
            previous = getattr(Agent, name, [])
            self.addCleanup(setattr, Agent, name, previous)
            setattr(Agent, name, [])
        state = random.getstate()
        self.addCleanup(random.setstate, state)
        random.seed(11)

    def agent(self, ac=0, ask=.005):
        a = RandomAgent(1, academic_capital=ac, claim_probability=1)
        a.review_ask = ask
        return a

    def world(self, agents=None, config=None, **kwargs):
        agents = agents or [self.agent(), self.agent(10), self.agent(20)]
        paper = Paper(agents[0], market_listed=True)
        paper.list_on_market(0)
        Agent.all_papers = [paper]
        env = Environment(agents=agents, papers=Agent.all_papers, history=History(),
                          market_mechanism='sampled_bidding', market_seed=11,
                          market_config=config or replace(SIM, market_candidate_limit=20), **kwargs)
        return env, paper

    def test_rank_depends_on_ac(self):
        m = ReviewMarketplace(SIM, [], 11)
        self.assertEqual(m.rank_candidates([ReviewOffer(1, 10, 50), ReviewOffer(2, 20, 50)])[0].reviewer_id, 2)
        self.assertEqual(m.rank_candidates([ReviewOffer(1, 30, 50), ReviewOffer(2, 20, 50)])[0].reviewer_id, 1)

    def test_rank_depends_on_price(self):
        m = ReviewMarketplace(SIM, [], 11)
        self.assertEqual(m.rank_candidates([ReviewOffer(1, 10, 25), ReviewOffer(2, 10, 50)])[0].reviewer_id, 1)
        self.assertEqual(m.rank_candidates([ReviewOffer(1, 10, 100), ReviewOffer(2, 10, 50)])[0].reviewer_id, 2)

    def test_talent_history_do_not_directly_change_selection(self):
        def winner(talent, history):
            agents = [self.agent(), self.agent(10), self.agent(20)]
            agents[1].intrinsic_talent = talent
            agents[1].peer_review_epsilon_history = history
            agents[1].peer_review_history = history
            env, _ = self.world(agents)
            env.timestep = 1
            env.review_market.clear(env)  # no production, work or forecast confound
            return env.review_market.trades[0].reviewer_id
        self.assertEqual(winner(.1, 0), winner(100, 10000))

    def test_agent_quote_budget_and_mutable_state_are_not_shared(self):
        a, b = self.agent(), self.agent()
        a.review_ask, a.review_max_share = .02, .03
        a.review_offer_multipliers['sentinel'] = 10
        self.assertEqual(b.review_ask_share(SIM), .005)
        self.assertNotIn('sentinel', b.review_offer_multipliers)
        p = Paper(b)
        self.assertEqual(b.review_market_request(p, SIM)[1], SIM.market_author_max_share)

    def test_one_quote_change_leaves_other_offers_unchanged(self):
        agents = [self.agent(), self.agent(10), self.agent(20)]
        agents[0].request_reviews_enabled = False
        env, _ = self.world(agents)
        env.review_market.clear(env)
        other = env.review_market.offers[2]
        agents[1].review_ask = .02
        env.review_market.clear(env)
        self.assertEqual(env.review_market.offers[2], other)
        self.assertEqual(agents[2].academic_capital, 20)

    def test_sampled_market_ignores_old_pricing_parameters(self):
        def run(**flags):
            env, _ = self.world(**flags)
            env.run(12)
            return env.history.actions, env.history.market_trades
        random.seed(11)
        one = run(pricing_policy='static_fair_market', use_scarcity_pricing=False,
                  use_competition_adjusted_forecast=False, use_merit_market_clearing=False)
        random.seed(11)
        two = run(pricing_policy='adaptive_multiplier', use_scarcity_pricing=True,
                  use_competition_adjusted_forecast=True, use_merit_market_clearing=True,
                  reviewer_pressure_exponent=10, adaptive_pricing_learning_rate=.9)
        self.assertEqual(one, two)

    def test_legacy_ignores_sampled_config(self):
        def run(config):
            random.seed(11)
            agents = [self.agent(), self.agent(10), self.agent(20)]
            p = Paper(agents[0], market_listed=True)
            Agent.all_papers = [p]
            env = Environment(agents=agents, papers=Agent.all_papers, history=History(),
                              market_mechanism='legacy', market_config=config)
            env.run(12)
            return env.history.actions, env.history.agent_capital
        self.assertEqual(run(SIM), run(replace(SIM, market_candidate_limit=1,
            market_default_ask_share=.5, market_author_max_share=.8, market_min_reviewer_ac=1e9)))

    def test_zero_budget_is_valid_config_and_cannot_match(self):
        env, paper = self.world(config=replace(SIM, market_author_max_share=0,
                                             market_release_policy='always'))
        env.run(3)
        self.assertFalse(paper.review_claimed)
        self.assertEqual(env.history.scalars['market_over_budget'][-1], 2)

    def test_all_decline_no_contract_or_temporary_quote_leak(self):
        env, p = self.world()
        for a in env.agents:
            a.accept_review_offer = lambda paper, share: False
        env.run_timestep()
        self.assertFalse(p.review_claimed)
        self.assertEqual(p.price_table, {})
        self.assertTrue(all(a.active_review_paper is None for a in env.agents))

    def test_acceptance_exception_cleans_temporary_quote(self):
        env, p = self.world()
        with patch.object(env.agents[2], 'accept_review_offer', side_effect=RuntimeError('test')):
            with self.assertRaisesRegex(RuntimeError, 'test'):
                env.run_timestep()
        self.assertEqual(p.price_table, {})
        self.assertFalse(p.review_claimed)

    def test_no_supply_no_requests_and_empty_population(self):
        env, p = self.world()
        for a in env.agents:
            a.claim_probability = 0
        env.run_timestep()
        self.assertFalse(p.review_claimed)
        self.assertEqual(env.review_market.metrics['offers'], 0)
        Agent.all_papers = []
        empty = Environment(agents=[], papers=[], market_mechanism='sampled_bidding')
        empty.run(3)
        self.assertEqual(empty.review_market.metrics['matches'], 0)

    def test_invalid_quotes_fail_without_claiming(self):
        for value in (0, -.1, math.nan, math.inf, 1.1):
            with self.subTest(value=value):
                agents = [self.agent(), self.agent(10, value)]
                env, p = self.world(agents)
                with self.assertRaises(ValueError):
                    env.run_timestep()
                self.assertFalse(p.review_claimed)

    def test_invalid_ac_and_requests_fail(self):
        for value in (-1, math.nan, math.inf):
            with self.subTest(ac=value):
                env, _ = self.world([self.agent(), self.agent(value)])
                with self.assertRaises(ValueError):
                    env.run_timestep()
            with self.subTest(minimum=value):
                env, _ = self.world()
                env.agents[0].review_min_ac = value
                with self.assertRaises(ValueError):
                    env.run_timestep()
        for budget in (-1, math.nan, math.inf, 1.1):
            with self.subTest(budget=budget):
                env, _ = self.world()
                env.agents[0].review_max_share = budget
                with self.assertRaises(ValueError):
                    env.run_timestep()

    def test_unsupported_training_supply_fails_at_construction(self):
        with self.assertRaisesRegex(ValueError, 'training supply'):
            Environment(agents=[], papers=[], market_mechanism='sampled_bidding',
                        unlimited_review_supply=True)

    def test_boolean_is_not_candidate_count(self):
        with self.assertRaises(ValueError):
            ReviewMarketplace(replace(SIM, market_candidate_limit=True), [], 11)

    def test_nonstandard_tick_never_exceeds_budget(self):
        env, p = self.world([self.agent(), self.agent(10, .00501)],
                            config=replace(SIM, market_share_tick=.003, market_author_max_share=.005))
        env.run_timestep()
        self.assertFalse(p.review_claimed)  # ask rounds up to .006, budget down to .003

    def test_ac_bucket_edges_and_unique_samples(self):
        agents = [self.agent(ac=i) for i in (0, 1, 10, 100, 1000, 10000)]
        env, _ = self.world(agents)
        agents[0].request_reviews_enabled = False
        env.review_market.clear(env)
        m = env.review_market
        for minimum in (0, 1, 10, 100, 1000, 10000, 1e6):
            rows = m.sample(minimum)
            self.assertEqual(len(rows), len({r.reviewer_id for r in rows}))
            self.assertEqual({r.reviewer_id for r in rows if r.ac >= minimum},
                             {i for i,a in enumerate(agents) if a.academic_capital >= minimum})

    def test_sampling_uniform_across_people_not_buckets(self):
        agents = [self.agent(0)] + [self.agent(100) for _ in range(9)]
        env, _ = self.world(agents, config=replace(SIM, market_candidate_limit=1))
        agents[0].request_reviews_enabled = False
        env.review_market.clear(env)
        counts = [0]*10
        for _ in range(5000):
            counts[env.review_market.sample(0)[0].reviewer_id] += 1
        # A deterministic wide guard catches sampling buckets uniformly (50/50).
        self.assertTrue(all(350 < n < 650 for n in counts), counts)

    def test_tie_breaks_do_not_privilege_first_id(self):
        m = ReviewMarketplace(SIM, [], 11)
        rows = [ReviewOffer(i, 0, 50) for i in range(5)]
        winners = [0]*5
        for _ in range(2000):
            winners[m.rank_candidates(rows)[0].reviewer_id] += 1
        self.assertTrue(all(280 < n < 520 for n in winners), winners)

    def test_market_rng_does_not_consume_global_rng(self):
        state = random.getstate()
        m = ReviewMarketplace(SIM, [], 11)
        m.rank_candidates([ReviewOffer(i, 0, 50) for i in range(5)])
        self.assertEqual(random.getstate(), state)

    def test_total_ac_changes_by_distributed_citation_budget(self):
        env, _ = self.world()
        process = env._process_citations
        distributed = []
        def track():
            value = process()
            distributed.append(value)
            return value
        with patch.object(env, '_process_citations', side_effect=track):
            for _ in range(40):
                before = sum(a.academic_capital for a in env.agents)
                env.run_timestep()
                after = sum(a.academic_capital for a in env.agents)
                # Use actual paper AC for the first step: supplied starting agent
                # AC is merely a public input until portfolio accounting refreshes.
                if env.timestep > 1:
                    self.assertAlmostEqual(after - before, distributed[-1])

    def test_disabling_citations_creates_no_ac(self):
        env, _ = self.world([self.agent(), self.agent(), self.agent()], citations_enabled=False)
        env.run(40)
        self.assertEqual(sum(a.academic_capital for a in env.agents), 0)


if __name__ == '__main__':
    unittest.main()
