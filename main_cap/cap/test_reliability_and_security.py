"""
Behaviour added 2026-12-01:

  * an answer sent twice is graded and saved once (both rounds), also when the
    server failed between grading it and saving it;
  * LLM re-grades that finish after the interview are swapped into the saved session;
  * a Full Interview's two sessions are linked;
  * practice options (length, subjects, focus topics);
  * "Focus next" keeps a place for technical topics; subject averages;
  * web_security: cross-site requests, headers, errors, rate limits, compression;
  * changing the password logs out other devices; data export; readiness check;
  * the memory live store forgets expired records and unused locks.
"""

import gzip
import json
import random
import threading
import time
import unittest
from unittest import mock

import conversation_engine as ce
import live_store
import session_history
import web_security
from _app_test_setup import app, signed_up_client
from database import db
from insights import _merge_focus
from models import InterviewSession, SessionTurn
from tech_interview import llm_judge
from tech_interview.bank import load_bank
from tech_interview.selector import select_questions
from test_live_store import PROFILE as BIGGER_PROFILE
from test_session_history import ANSWER, HistoryTestCase

TECH_ANSWER = "It splits memory into fixed size pages and frames, and a page table maps between them."


class TestRound1AnswerSentTwice(HistoryTestCase):
    def setUp(self):
        self.client, account = signed_up_client(BIGGER_PROFILE)     # enough questions to repeat some
        self.resume = account["current_resume"]

    def _reply(self, conversation_id, turn_number, answer=ANSWER):
        return self.client.post("/api/resume-discussion-v2/reply", json={
            "session_id": conversation_id, "answer": answer, "turn_number": turn_number})

    def _saved_turns(self):
        session_id = self.sessions()[0]["id"]
        return self.client.get(f"/api/sessions/{session_id}").get_json()["session"]["turns"]

    def test_repeat_gets_the_same_response_and_is_saved_once(self):
        cid = self.start_discussion()["conversation_id"]
        first = self._reply(cid, 1)
        again = self._reply(cid, 1)
        self.assertEqual((first.status_code, again.status_code), (200, 200))
        self.assertEqual(first.get_json(), again.get_json())
        self.assertEqual(len(self._saved_turns()), 1)
        self.assertEqual(self._reply(cid, 2).get_json()["turn_number"], 3)
        self.assertEqual([t["turn_number"] for t in self._saved_turns()], [1, 2])

    def test_answer_for_an_older_question_is_refused_with_the_current_one(self):
        cid = self.start_discussion()["conversation_id"]
        self._reply(cid, 1)
        self._reply(cid, 2)
        stale = self._reply(cid, 1)
        self.assertEqual(stale.status_code, 409)
        self.assertEqual(stale.get_json()["current_question"]["turn_number"], 3)
        self.assertEqual(len(self._saved_turns()), 2)

    def test_answer_graded_but_not_saved_is_saved_by_the_repeat(self):
        cid = self.start_discussion()["conversation_id"]
        with mock.patch("session_history.record_resume_discussion_turn", side_effect=RuntimeError("disk full")):
            failed = self._reply(cid, 1)
        self.assertEqual(failed.status_code, 500)
        self.assertNotIn("disk full", failed.get_data(as_text=True))
        self.assertEqual(self._reply(cid, 1).status_code, 200)
        self.assertEqual([t["turn_number"] for t in self._saved_turns()], [1])
        self.assertEqual(self._reply(cid, 2).status_code, 200)

    def test_repeat_works_from_the_record_alone(self):
        cid = self.start_discussion()["conversation_id"]
        first = self._reply(cid, 1).get_json()
        ce._cache.drop(cid)          # another worker
        self.assertEqual(self._reply(cid, 1).get_json(), first)

    def test_last_answer_repeated_after_completion(self):
        cid = self.start_discussion()["conversation_id"]
        turn, last = 1, None
        for _ in range(ce.RESUME_DISCUSSION_QUESTION_BUDGET + 3):
            last = self._reply(cid, turn).get_json()
            if last["is_completed"]:
                break
            turn = last["turn_number"]
        self.assertTrue(last["is_completed"])
        self.assertEqual(self._reply(cid, turn).get_json(), last)
        self.assertEqual(len(self._saved_turns()), turn)

    def test_odd_bodies_are_not_server_errors(self):
        cid = self.start_discussion()["conversation_id"]
        for body in ({"session_id": cid, "answer": 5}, {"session_id": cid, "answer": ANSWER, "turn_number": "x"}):
            self.assertEqual(self.client.post("/api/resume-discussion-v2/reply", json=body).status_code, 200)
        self.assertEqual(self.client.post("/api/resume-discussion-v2/reply", data="not json").status_code, 404)
        self.assertEqual(self.client.post("/api/resume-discussion-v2/reply", json=["list"]).status_code, 404)

    def test_long_answers_are_cut_like_round_2(self):
        cid = self.start_discussion()["conversation_id"]
        self._reply(cid, 1, "word " * 5000)
        self.assertLessEqual(len(self._saved_turns()[0]["answer_text"]), 5000)


class TestRound2AnswerSentTwice(unittest.TestCase):
    def setUp(self):
        self.client, _ = signed_up_client()
        start = self.client.post("/api/tech-interview/start", json={"mode": "round2"}).get_json()
        self.id, self.prompt = start["session"]["id"], start["prompt"]

    def _answer(self, step, answer=TECH_ANSWER):
        return self.client.post(f"/api/tech-interview/{self.id}/answer", json={"answer": answer, "step": step})

    def test_steps_count_every_answer_and_a_repeat_changes_nothing(self):
        self.assertEqual(self.prompt["step"], 0)
        prompt = self.prompt
        for expected in range(6):
            self.assertEqual(prompt["step"], expected)
            first = self._answer(expected).get_json()
            again = self._answer(expected).get_json()
            self.assertTrue(again["repeated"])
            self.assertEqual(again["prompt"], first["prompt"])
            self.assertEqual(again["questions_answered"], first["questions_answered"])
            prompt = first["prompt"]
        stale = self._answer(1)
        self.assertEqual(stale.status_code, 409)
        self.assertEqual(stale.get_json()["prompt"], prompt)

    def test_failure_before_saving_the_state_grades_the_answer_once(self):
        step, saved = 0, 0
        while saved == 0:       # until a question closes
            with mock.patch("session_history.save_tech_interview", side_effect=RuntimeError("redis down")):
                self.assertEqual(self._answer(step, "idk").status_code, 500)
            body = self._answer(step, "idk").get_json()
            self.assertNotIn("repeated", body)
            saved, step = body["questions_answered"], step + 1
        detail = self.client.get(f"/api/sessions/{self.id}").get_json()["session"]
        self.assertEqual([t["turn_number"] for t in detail["turns"]], [1])

    def test_without_step_nothing_changes(self):
        reply = self.client.post(f"/api/tech-interview/{self.id}/answer", json={"answer": TECH_ANSWER})
        self.assertEqual(reply.status_code, 200)


class TestLateRegrades(HistoryTestCase):
    def test_round2_regrade_finishing_after_the_end_reaches_the_saved_session(self):
        # a fixed question and a partial, on-topic answer (an off-topic one is refused LLM marks)
        question = next(q for q in load_bank() if len(q.key_points) >= 3)
        answer = question.key_points[0].point
        with mock.patch("session_routes.select_questions", return_value=[question, *load_bank()[1:5]]):
            start = self.client.post("/api/tech-interview/start", json={"mode": "standalone", "length": 5}).get_json()
        session_id = start["session"]["id"]
        gate, asked = threading.Event(), []

        def slow_judge(question, answer):
            asked.append(question.id)
            gate.wait(20)
            return {"verdicts": ["covered"] * len(question.key_points), "wrong": False, "holistic": 1.0}

        with mock.patch.dict("os.environ", {"CAP_TECH_LLM_GRADE": "1"}), \
                mock.patch.object(llm_judge.OllamaJudge, "judge", side_effect=slow_judge), \
                mock.patch.object(llm_judge.OllamaJudge, "judge_followup", return_value="missing"), \
                mock.patch.object(ce, "REGRADE_WAIT_SECONDS", 0.0):
            for _ in range(10):
                body = self.client.post(f"/api/tech-interview/{session_id}/answer", json={"answer": answer}).get_json()
                if body["questions_answered"] >= 1:
                    break
            report = self.client.post(f"/api/tech-interview/{session_id}/end", json={}).get_json()
            self.assertEqual(report["pending_regrades"], 1)
            before = report["questions"][0]["score"]
            unchanged = self.client.get(f"/api/sessions/{session_id}").get_json()["session"]
            self.assertEqual(unchanged["turns"][0]["overall_score"], before)
            gate.set()
            deadline = time.time() + 20
            while live_store.get_store().get(f"techregrade:{session_id}:0") is None and time.time() < deadline:
                time.sleep(0.05)
        after = self.client.get(f"/api/sessions/{session_id}").get_json()["session"]
        turn = after["turns"][0]
        self.assertGreater(turn["overall_score"], before)
        self.assertIn("llm_grade", turn["evaluation"])
        self.assertEqual(after["overall_score"], turn["overall_score"])
        self.assertEqual(after["summary"]["average_score"], turn["overall_score"])
        listed = next(s for s in self.sessions() if s["id"] == session_id)
        self.assertEqual(listed["overall_score"], turn["overall_score"])

    def test_round1_regrade_finishing_after_the_end_updates_score_and_feedback(self):
        cid = self.start_discussion()["conversation_id"]
        self.reply(cid)
        end = self.end(cid).get_json()
        session = self.sessions()[0]
        evaluation = dict(end["evaluations"][0], overall_score=0.91, grade="excellent")
        with app.app_context():
            session_history.note_late_regrades(db.session.get(InterviewSession, session["id"]), [0], cid)
        with mock.patch.object(ce, "take_late_regrade", return_value=None):
            self.assertEqual(self.sessions()[0]["overall_score"], session["overall_score"])
        with mock.patch.object(ce, "take_late_regrade", return_value=evaluation):
            self.assertEqual(self.sessions()[0]["overall_score"], 0.91)
        detail = self.client.get(f"/api/sessions/{session['id']}").get_json()["session"]
        self.assertTrue(detail["turns"][0]["evaluation"]["llm_regraded"])
        self.assertIn("feedback", detail["summary"])
        with app.app_context():
            user_id = db.session.get(InterviewSession, session["id"]).user_id
        self.assertIsNone(live_store.get_store().get(f"late:{user_id}"))

    def test_abandoning_cancels_queued_regrades(self):
        future = mock.Mock()
        llm_judge._futures[(987654, 0)] = future
        llm_judge.discard(987654)
        future.cancel.assert_called_once()
        self.assertEqual(llm_judge.pending(987654), [])


class TestLinkedRounds(HistoryTestCase):
    def test_round2_is_linked_to_its_round1_both_ways(self):
        started = self.start_discussion()
        self.reply(started["conversation_id"])
        self.end(started["conversation_id"])
        round1 = started["saved_session_id"]
        round2 = self.client.post("/api/tech-interview/start", json={
            "mode": "round2", "round1_session_id": round1}).get_json()["session"]
        self.assertEqual(round2["linked_session_id"], round1)
        for here, there in ((round1, round2["id"]), (round2["id"], round1)):
            detail = self.client.get(f"/api/sessions/{here}").get_json()["session"]
            self.assertEqual(detail["linked_session"]["id"], there)
        # deleting one keeps the other
        self.client.delete(f"/api/sessions/{round1}")
        detail = self.client.get(f"/api/sessions/{round2['id']}").get_json()["session"]
        self.assertIsNone(detail["linked_session_id"])
        self.assertIsNone(detail["linked_session"])

    def test_only_an_own_finished_unlinked_round1_can_be_linked(self):
        started = self.start_discussion()
        self.reply(started["conversation_id"])
        self.end(started["conversation_id"])
        round1 = started["saved_session_id"]
        other, _ = signed_up_client()

        def link(client, value):
            return client.post("/api/tech-interview/start", json={
                "mode": "round2", "round1_session_id": value}).get_json()["session"]["linked_session_id"]

        self.assertIsNone(link(other, round1))
        self.assertIsNone(link(self.client, 10 ** 6))
        self.assertIsNone(link(self.client, "1"))
        self.assertIsNone(link(self.client, True))
        self.assertEqual(link(self.client, round1), round1)
        self.assertIsNone(link(self.client, round1))     # already has its Round 2


class TestPractice(unittest.TestCase):
    def setUp(self):
        self.client, _ = signed_up_client()

    def _start(self, **options):
        return self.client.post("/api/tech-interview/start", json={"mode": "standalone", **options})

    def test_options_match_the_bank(self):
        options = self.client.get("/api/tech-interview/options").get_json()
        self.assertEqual({s["id"] for s in options["subjects"]}, {q.subject for q in load_bank()})
        self.assertEqual(sum(s["questions"] for s in options["subjects"]), len(load_bank()))
        self.assertIn(options["default_length"], options["lengths"])

    def test_length_and_subject_are_respected(self):
        for length in (5, 10, 15):
            self.assertEqual(self._start(length=length).get_json()["prompt"]["total"], length)
        prompt = self._start(length=5, subjects=["dbms"]).get_json()["prompt"]
        self.assertEqual(prompt["subject"], "dbms")

    def test_bad_options_are_refused(self):
        for options in ({"length": 7}, {"length": True}, {"length": "5"}, {"subjects": ["cooking"]},
                        {"subjects": "os"}, {"subjects": [1]}, {"topics": "x"}):
            self.assertEqual(self._start(**options).status_code, 400, options)
        self.assertEqual(self._start(topics=["no.such.topic", 4]).status_code, 201)

    def test_focus_topics_come_first_up_to_half(self):
        bank = load_bank()
        topics = list(dict.fromkeys(q.topic_id for q in bank))
        for seed in range(20):
            rng = random.Random(seed)
            focus = rng.sample(topics, 4)
            chosen = select_questions(bank, 10, rng=rng, focus_topics=focus)
            self.assertEqual(len(chosen), 10)
            self.assertEqual(len({q.topic_id for q in chosen}), 10)
            self.assertTrue(set(focus) <= {q.topic_id for q in chosen})
            many = select_questions(bank, 5, rng=rng, focus_topics=topics[:5])
            self.assertEqual(len(many), 5)
            self.assertGreaterEqual(len({q.topic_id for q in many} & set(topics[:5])), 2)

    def test_single_subject_rounds_fill_up(self):
        bank = load_bank()
        for subject in {q.subject for q in bank}:
            chosen = select_questions(bank, 15, rng=random.Random(1), subjects=[subject])
            self.assertEqual({q.subject for q in chosen}, {subject})
            self.assertEqual(len(chosen), 15, subject)


class TestInsights(unittest.TestCase):
    def test_technical_topics_keep_one_place(self):
        resume = [{"key": f"r{i}"} for i in range(3)]
        tech = [{"key": f"t{i}"} for i in range(3)]
        keys = lambda items: [i["key"] for i in items]          # noqa: E731
        self.assertEqual(keys(_merge_focus(resume, tech)), ["r0", "r1", "t0"])
        self.assertEqual(keys(_merge_focus(resume, [])), ["r0", "r1", "r2"])
        self.assertEqual(keys(_merge_focus([], tech)), ["t0", "t1", "t2"])
        self.assertEqual(keys(_merge_focus(resume[:1], tech)), ["r0", "t0", "t1"])

    def test_subject_averages_and_practisable_focus(self):
        client, _ = signed_up_client()
        start = client.post("/api/tech-interview/start", json={"mode": "standalone", "length": 5}).get_json()
        for _ in range(6):
            client.post(f"/api/tech-interview/{start['session']['id']}/answer", json={"answer": "I don't know"})
        client.post(f"/api/tech-interview/{start['session']['id']}/end", json={})
        insights = client.get("/api/insights").get_json()
        self.assertTrue(insights["subjects"])
        self.assertEqual(sorted(s["average"] for s in insights["subjects"]),
                         [s["average"] for s in insights["subjects"]])
        topic_ids = {q.topic_id for q in load_bank()}
        self.assertTrue(insights["focus"])
        self.assertTrue(all(f["topic_id"] in topic_ids for f in insights["focus"]))

    def test_attention_numbers_must_be_real_numbers(self):
        clean = session_history._sanitize_attention(
            {"totalWarnings": float("nan"), "sessionMs": float("inf"), "faceAbsentWarnings": -4,
             "attentionScore": 900, "livenessRechecks": 2, "livenessFailures": True})
        self.assertEqual(clean, {"attentionScore": 100.0, "livenessRechecks": 2.0})


class TestWebSecurity(unittest.TestCase):
    def setUp(self):
        self.client, _ = signed_up_client()

    def test_cross_site_changes_are_refused(self):
        post = lambda **headers: self.client.post("/api/auth/logout", headers=headers).status_code   # noqa: E731
        self.assertEqual(post(**{"Sec-Fetch-Site": "cross-site"}), 403)
        self.assertEqual(post(Origin="https://evil.example"), 403)
        self.assertEqual(post(Origin="null"), 403)
        # reading stays possible (SameSite=Lax decides what a cross-site read can see)
        self.assertEqual(self.client.get("/api/auth/me", headers={"Origin": "https://evil.example"}).status_code, 200)
        self.assertEqual(post(**{"Sec-Fetch-Site": "same-origin", "Origin": "http://localhost"}), 200)

    def test_headers(self):
        page = self.client.get("/")
        self.assertIn("frame-ancestors 'none'", page.headers["Content-Security-Policy"])
        self.assertEqual(page.headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(self.client.get("/api/auth/me").headers["Cache-Control"], "no-store")
        vendored = self.client.get("/static/models/face_landmarker.task")
        self.assertIn("max-age", vendored.headers["Cache-Control"])
        vendored.close()

    def test_errors_are_json_under_api_and_hide_details(self):
        self.assertEqual(self.client.get("/api/nothing-here").get_json(), {"error": "Not found."})
        wrong = self.client.get("/api/auth/login")
        self.assertEqual((wrong.status_code, wrong.get_json()["error"]), (405, "Method not allowed."))
        with mock.patch("insights.build_insights", side_effect=RuntimeError("SELECT secret FROM users")):
            crash = self.client.get("/api/insights")
        self.assertEqual(crash.status_code, 500)
        self.assertNotIn("secret", crash.get_data(as_text=True))

    def test_page_is_compressed_for_browsers_that_accept_it(self):
        plain = self.client.get("/")
        self.assertNotIn("Content-Encoding", plain.headers)
        packed = self.client.get("/", headers={"Accept-Encoding": "gzip"})
        self.assertEqual(packed.headers["Content-Encoding"], "gzip")
        self.assertEqual(gzip.decompress(packed.data), plain.data)
        self.assertLess(len(packed.data), len(plain.data) / 3)

    def test_rate_limit_counts_and_resets(self):
        with app.test_request_context("/"):
            self.assertEqual([web_security.limited("t", 2, 60, "me") for _ in range(3)], [False, False, True])
            self.assertFalse(web_security.limited("t", 2, 60, "someone else"))
            with mock.patch("time.time", return_value=time.time() + 61):
                self.assertFalse(web_security.limited("t", 2, 60, "me"))

    def test_password_cannot_be_guessed_from_a_logged_in_session(self):
        codes = [self.client.post("/api/auth/change-password", json={"current_password": "wrong"}).status_code
                 for _ in range(6)]
        self.assertEqual(codes, [401] * 5 + [429])
        self.assertEqual(self.client.delete("/api/auth/account", json={"password": "wrong"}).status_code, 429)

    def test_changing_the_password_logs_out_other_devices_only(self):
        email = self.client.get("/api/auth/me").get_json()["user"]["email"]
        other = app.test_client()
        other.post("/api/auth/login", json={"email": email, "password": "secret123", "remember": True})
        self.assertEqual(other.get("/api/auth/me").status_code, 200)
        changed = self.client.post("/api/auth/change-password", json={
            "current_password": "secret123", "new_password": "another456"})
        self.assertEqual(changed.status_code, 200, changed.get_json())
        self.assertEqual(self.client.get("/api/auth/me").status_code, 200)
        self.assertEqual(other.get("/api/auth/me").status_code, 401)

    def test_export_has_everything_but_the_password(self):
        export = self.client.get("/api/auth/export")
        self.assertIn("attachment", export.headers["Content-Disposition"])
        data = json.loads(export.data)
        self.assertEqual(len(data["resumes"]), 1)
        self.assertIn("parsed_profile", data["resumes"][0])
        self.assertIn("sessions", data)
        self.assertNotIn("password", export.get_data(as_text=True).lower())

    def test_candidate_profile_is_the_owners_only(self):
        resume = self.client.get("/api/resumes").get_json()["resumes"][0]["id"]
        profile = self.client.post(f"/api/resumes/{resume}/use").get_json()["session_id"]
        self.assertEqual(self.client.get(f"/api/candidate-profile/{profile}").status_code, 200)
        other, _ = signed_up_client()
        self.assertEqual(other.get(f"/api/candidate-profile/{profile}").status_code, 404)

    def test_readiness(self):
        ready = self.client.get("/health/ready")
        self.assertEqual((ready.status_code, ready.get_json()["status"]), (200, "ready"))
        with mock.patch("tech_interview.bank.load_bank", return_value=()):
            self.assertEqual(self.client.get("/health/ready").status_code, 503)


class TestMemoryStoreStaysSmall(unittest.TestCase):
    def test_expired_records_are_dropped_without_being_read(self):
        store = live_store.MemoryLiveStore()
        store.put("old", {"x": 1}, ttl=-1)
        store._next_sweep = 0
        store.put("new", {"x": 2})
        self.assertEqual(list(store._data), ["new"])

    def test_locks_are_removed_when_nobody_holds_or_waits(self):
        store = live_store.MemoryLiveStore()
        with store.lock("a"), store.lock("a"), store.lock("b"):
            self.assertEqual(set(store._locks), {"a", "b"})
        self.assertEqual(store._locks, {})


class TestAvailabilityIsRecheckedSoonerAfterANo(unittest.TestCase):
    def test_both_rounds(self):
        self.assertLess(ce.UNAVAILABLE_RECHECK_SECONDS, ce.AVAILABILITY_RECHECK_SECONDS)
        with mock.patch.dict("os.environ", {"CAP_TECH_LLM_GRADE": "auto"}), \
                mock.patch.dict(llm_judge._availability, {"checked_at": time.monotonic() - 60, "available": False}), \
                mock.patch.object(llm_judge.OllamaJudge, "available", return_value=True):
            self.assertTrue(llm_judge.enabled())


if __name__ == "__main__":
    unittest.main()
