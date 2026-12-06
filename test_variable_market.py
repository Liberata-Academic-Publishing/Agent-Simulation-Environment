"""Stateful quote/budget behaviour, configuration plumbing and contract isolation."""
from dataclasses import replace
import math
import unittest

from config import SIM
from History import History
from ReviewMarketplace import ReviewMarketplace
from ReviewSeller import ReviewSeller
from run_simulation import parse_args, build_run_config
import test_market_dependencies as dependency_fixtures


class VariableMarketTest(unittest.TestCase):
    setUp = dependency_fixtures.MarketDependencyTest.setUp
    agent = dependency_fixtures.MarketDependencyTest.agent
    world = dependency_fixtures.MarketDependencyTest.world

    def test_matched_seller_raises_next_ask(self):
        a = self.agent()
        seller = ReviewSeller(a)
        self.assertEqual(seller.quote_ticks(SIM), 50)
        seller.record_outcome(SIM, True)
        self.assertEqual(seller.quote_ticks(SIM), 51)

    def test_unmatched_seller_lowers_ask_with_configured_step(self):
        seller = ReviewSeller(self.agent())
        c = replace(SIM, market_ask_decrease_ticks=7)
        seller.quote_ticks(c)
        seller.record_outcome(c, False)
        self.assertEqual(seller.quote_ticks(c), 43)

    def test_ask_bounds_are_respected(self):
        c = replace(SIM, market_ask_min_share=.004, market_ask_max_share=.006,
                    market_ask_increase_ticks=1000, market_ask_decrease_ticks=1000)
        seller = ReviewSeller(self.agent())
        seller.quote_ticks(c)
        seller.record_outcome(c, True)
        self.assertEqual(seller.quote_ticks(c), 60)
        seller.record_outcome(c, False)
        self.assertEqual(seller.quote_ticks(c), 40)

    def test_fixed_quote_mode_retains_explicit_strategy_value(self):
        c = replace(SIM, market_quote_policy='fixed')
        a = self.agent(ask=.02)
        seller = ReviewSeller(a)
        self.assertEqual(seller.quote_ticks(c), 200)
        seller.record_outcome(c, True)
        self.assertEqual(seller.quote_ticks(c), 200)

    def test_waiting_request_budget_rises_and_caps(self):
        c = replace(SIM, market_author_initial_share=.001,
                    market_author_max_share=.002, market_budget_increase_ticks=5)
        env, p = self.world(config=c)
        for a in env.agents:
            a.claim_probability = 0
        env.run(5)
        self.assertFalse(p.review_claimed)
        self.assertEqual([r['budget_ticks'] for r in env.history.market_requests], [10,15,20,20,20])

    def test_static_budget_uses_author_cap(self):
        env, p = self.world(config=replace(SIM, market_budget_policy='static'))
        env.run_timestep()
        self.assertEqual(env.history.market_requests[0]['budget_ticks'], 500)

    def test_success_lowers_author_next_start_budget(self):
        env, _ = self.world()
        env.run_timestep()
        self.assertEqual(env.review_market.author_budget_ticks[env.agents[0]],99)

    def test_no_external_demand_does_not_change_quote(self):
        env, _ = self.world()
        for a in env.agents:
            a.request_reviews_enabled = False
        env.run(3)
        self.assertEqual([s.ask_ticks for s in env.review_market.sellers], [50,50,50])

    def test_self_demand_does_not_change_own_quote(self):
        env, _ = self.world()
        env.run_timestep()
        self.assertEqual(env.review_market.sellers[0].ask_ticks,50)

    def test_refusing_unprofitable_work_does_not_lower_ask(self):
        env, _ = self.world()
        for a in env.agents[1:]:
            a.accept_review_offer = lambda paper, share: False
        env.run_timestep()
        self.assertTrue(all(s.ask_ticks == 50 for s in env.review_market.sellers))

    def test_ac_ineligible_demand_does_not_change_quote(self):
        env, _ = self.world()
        env.agents[0].review_min_ac = 1e10
        env.run_timestep()
        self.assertTrue(all(s.ask_ticks == 50 for s in env.review_market.sellers))

    def test_individual_seller_states_are_independent(self):
        first, second = ReviewSeller(self.agent()), ReviewSeller(self.agent())
        first.quote_ticks(SIM)
        second.quote_ticks(SIM)
        first.record_outcome(SIM, True)
        self.assertEqual(second.quote_ticks(SIM),50)

    def test_busy_seller_and_locked_contract(self):
        env, p = self.world()
        env.run_timestep()
        trade = env.history.market_trades[0]
        seller = env.review_market.sellers[trade['reviewer_id']]
        seller.record_outcome(SIM,True)
        self.assertIsNone(seller.quote_ticks(SIM))
        self.assertEqual(p.agreed_review_share,.005)

    def test_released_request_can_be_withdrawn_without_stale_budget(self):
        env, p = self.world()
        for a in env.agents:
            a.claim_probability = 0
        env.run_timestep()
        self.assertIn(p, env.review_market.request_budget_ticks)
        env.agents[0].request_reviews_enabled = False
        env.run_timestep()
        self.assertNotIn(p, env.review_market.request_budget_ticks)

    def test_budget_release_policy_is_configurable(self):
        env, p = self.world(config=replace(SIM,market_author_max_share=0,
                                           market_release_policy='budget'))
        env.run_timestep()
        self.assertEqual(env.review_market.metrics['requests'],0)
        self.assertFalse(p.market_listed)

    def test_quote_and_request_history_roundtrip(self):
        env, _ = self.world()
        env.run(5)
        data = env.history.to_dict()
        restored = History.from_dict(data).to_dict()
        self.assertTrue(data['market_quotes'])
        self.assertEqual(data['market_quotes'],restored['market_quotes'])
        self.assertEqual(data['market_requests'],restored['market_requests'])
        self.assertEqual(data['market_metadata']['market_quote_policy'],'adaptive')

    def test_cli_and_archive_config_keep_actual_values(self):
        args = parse_args(['--market-quote-policy','fixed','--market-budget-policy','static',
                           '--market-ask-increase-ticks','9','--market-ac-bin-edges','2,20,200'])
        self.assertEqual(args.market_ask_increase_ticks,9)
        self.assertEqual(args.market_ac_bin_edges,(2,20,200))
        c = replace(SIM,market_quote_policy=args.market_quote_policy,
                    market_ask_increase_ticks=args.market_ask_increase_ticks)
        saved = build_run_config(market_mechanism='sampled_bidding',market_config=c)
        self.assertEqual(saved['market_quote_policy'],'fixed')
        self.assertEqual(saved['market_ask_increase_ticks'],9)

    def test_invalid_policy_parameters(self):
        for options in ({'market_quote_policy':'unknown'}, {'market_budget_policy':'unknown'},
                        {'market_release_policy':'unknown'}, {'market_ask_increase_ticks':-1},
                        {'market_budget_decrease_ticks':True}, {'market_ask_min_share':math.nan},
                        {'market_ask_min_share':.03,'market_ask_max_share':.01},
                        {'market_share_tick':.1,'market_ask_max_share':.05}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                ReviewMarketplace(replace(SIM,**options),[],11)


if __name__ == '__main__':
    unittest.main()
