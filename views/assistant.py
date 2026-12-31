"""Questions about the donations. Chats with a key, and shows ready answers without one."""

from __future__ import annotations

import hashlib
import logging

import streamlit as st

from core import config
from core.ai import AIProblem, KeyProblem, ask
from core.answers import Facts, gather, instructions
from core.data_loader import is_sample
from utils.charts import fmt_egp, percent
from utils.i18n import get_lang, t

log = logging.getLogger(__name__)
MAX_MESSAGES = 40       # the owner of the key pays for every one
REMEMBERED_MESSAGES = 10
QUESTIONS = ("q_today", "q_yesterday", "q_year", "q_accuracy")


def ready_answers(f: Facts) -> dict[str, str]:
    answers = {}
    if f.so_far is None:
        answers["q_today"] = t("a_today_no_feed", forecast=fmt_egp(f.forecast))
    else:
        answers["q_today"] = t("a_today", forecast=fmt_egp(f.forecast), so_far=fmt_egp(f.so_far),
                               pct=percent(f.so_far / f.forecast * 100 if f.forecast else 0))
    if f.yesterday and f.yesterday_forecast is not None:
        answers["q_yesterday"] = t("a_yesterday", forecast=fmt_egp(f.yesterday_forecast), actual=fmt_egp(f.yesterday),
                                   error=percent((f.yesterday_forecast - f.yesterday) / f.yesterday * 100, sign=True))
    answers["q_year"] = t("a_year", actual=fmt_egp(f.year_actual), forecast=fmt_egp(f.year_forecast))
    if f.accuracy:
        answers["q_accuracy"] = t("a_accuracy", days=f.accuracy["days"], miss=percent(f.accuracy["miss_pct"]),
                                  naive=percent(f.accuracy["naive_pct"]), inside=f.accuracy["in_range"])
    return {q: answers.get(q, t("a_unknown")) for q in QUESTIONS}


def show_answers(f: Facts) -> None:
    for question, answer in ready_answers(f).items():
        with st.expander(t(question), expanded=True):
            st.markdown(answer)


def chat(f: Facts, provider: str, key: str, key_id: str) -> None:
    history: list[dict] = st.session_state.setdefault("chat", [])
    st.caption(t("assistant_model", model=config.get_llm_model(provider)))
    clicked = None
    if not history:
        with st.container(horizontal=True):
            for question in QUESTIONS:
                if st.button(t(question), key=f"ask_{question}"):
                    clicked = t(question)
    for message in history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    full = len(history) >= MAX_MESSAGES
    if full:
        st.info(t("assistant_limit"))
    question = st.chat_input(t("assistant_ask"), max_chars=1000, disabled=full) or clicked
    if question and not full:
        with st.chat_message("user"):
            st.markdown(question)
        asked = [*history, {"role": "user", "content": question}]
        try:
            with st.chat_message("assistant"), st.spinner(t("assistant_thinking")):
                # The first message sent has to be a question, so an even number of older ones is dropped
                recent = asked[-(REMEMBERED_MESSAGES + 1):]
                answer = ask(provider, key, instructions(f, is_sample()), recent)
        except KeyProblem as e:
            log.warning("The AI key does not work: %s", e)
            st.session_state["broken_key"] = key_id
            st.rerun()
        except AIProblem as e:
            log.warning("No answer from the AI: %s", e)
            st.error(t("assistant_error"))
            return
        st.session_state["chat"] = [*asked, {"role": "assistant", "content": answer}]
        st.rerun()

    if history:
        with st.container(horizontal=True, horizontal_alignment="right"):
            st.download_button(t("assistant_save"), icon=":material/download:", file_name="chat.txt",
                               data="\n\n".join(f"{m['role']}: {m['content']}" for m in history))
            if st.button(t("assistant_clear"), icon=":material/delete_sweep:"):
                st.session_state["chat"] = []
                st.rerun()


st.title(t("assistant_title"))
facts = gather("program_name_ar" if get_lang() == "ar" else "program_name_en")
if facts is None:
    st.info(t("no_data"))
    st.stop()

provider, key = config.get_llm_provider()
# A key that failed is remembered by its fingerprint, so a new key in .env is tried at once
key_id = hashlib.sha256(f"{provider}:{config.get_llm_model(provider) if provider else ''}:{key}".encode()).hexdigest()
if key and st.session_state.get("broken_key") != key_id:
    chat(facts, provider, key, key_id)
elif key:
    st.warning(t("assistant_key_problem"))
    show_answers(facts)
    if st.button(t("assistant_retry"), icon=":material/refresh:"):
        st.session_state.pop("broken_key")
        st.rerun()
else:
    st.caption(t("assistant_off"))
    show_answers(facts)
