from __future__ import annotations

from pathlib import Path
from textwrap import dedent


def write_doc(path: Path, frontmatter: dict, body: str) -> None:
    lines = ["---"]
    for key, value in frontmatter.items():
        if isinstance(value, str):
            lines.append(f"{key}: {value}")
        else:
            lines.append(f"{key}: {value}")
    lines.append("---")
    lines.append("")
    lines.append(body.strip() + "\n")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    out_dir = Path("data/knowledge")
    out_dir.mkdir(parents=True, exist_ok=True)

    docs = []

    # 9 tactic docs
    tactic_specs = [
        ("tactic_winback_email_001", "high_value_lapsed", "email", 25, 12, "High-Value Lapsed Win-Back Email"),
        ("tactic_abandoned_cart_001", "new_but_inactive", "email", 15, 9, "Abandoned Cart Recovery Sequence"),
        ("tactic_discount_ladder_001", "declining_frequency", "email", 20, 10, "Reactivation Discount Ladder"),
        ("tactic_loyalty_refresh_001", "vip_at_risk", "email", 20, 11, "Loyalty Rewards Refresh"),
        ("tactic_we_miss_you_sms_001", "one_time_buyers", "sms", 15, 7, "We Miss You SMS"),
        ("tactic_cross_sell_followup_001", "seasonal_only", "email", 10, 6, "Cross-Sell Follow-Up"),
        ("tactic_free_shipping_001", "declining_frequency", "email", 0, 8, "Free Shipping Incentive"),
        ("tactic_bundle_offer_001", "one_time_buyers", "email", 18, 9, "Bundle Offer Recovery"),
        ("tactic_surprise_gift_001", "vip_at_risk", "email", 12, 8, "Surprise Gift Thank-You"),
    ]
    for doc_id, segment, channel, max_discount_pct, lift, title in tactic_specs:
        body = dedent(
            f"""
            # {title}

            ## When to use
            Apply for the `{segment}` segment when churn signals are elevated and communication budget allows intervention this week.

            ## Steps
            - Personalize using customer's last purchased category.
            - Keep discount at or below {max_discount_pct}%.
            - Include no more than 3 recommended items.
            - Add a clear single CTA and expiry window.

            ## Guardrails
            - Do not combine with another monetary offer in the same 14-day window.
            - Respect contact frequency policy before sending.
            """
        )
        docs.append(
            (
                f"{doc_id}.md",
                {
                    "doc_id": doc_id,
                    "type": "tactic",
                    "segment": segment,
                    "channel": channel,
                    "max_discount_pct": max_discount_pct,
                    "expected_lift_pct": lift,
                },
                body,
            )
        )

    # 6 segment playbooks
    segments = [
        ("segment_high_value_lapsed_001", "high_value_lapsed", 25, "Prioritize margin-safe offers and curated premium picks."),
        ("segment_one_time_buyers_001", "one_time_buyers", 18, "Focus on second-purchase activation within 30 days."),
        ("segment_seasonal_only_001", "seasonal_only", 15, "Nudge ahead of expected seasonal demand peaks."),
        ("segment_declining_frequency_001", "declining_frequency", 20, "Recover cadence with low-friction offers and reminders."),
        ("segment_new_but_inactive_001", "new_but_inactive", 15, "Provide onboarding education and confidence-building incentives."),
        ("segment_vip_at_risk_001", "vip_at_risk", 20, "Use concierge tone and loyalty-first messaging."),
    ]
    for doc_id, segment, max_discount_pct, guidance in segments:
        body = dedent(
            f"""
            # Segment Playbook: {segment}

            ## Profile
            Customers in `{segment}` show behavior patterns associated with higher churn probability.

            ## Recommended approach
            {guidance}

            ## Offer policy
            Maximum discount for this segment is {max_discount_pct}%.
            """
        )
        docs.append(
            (
                f"{doc_id}.md",
                {
                    "doc_id": doc_id,
                    "type": "segment_playbook",
                    "segment": segment,
                    "max_discount_pct": max_discount_pct,
                },
                body,
            )
        )

    # 6 policy docs
    policies = [
        ("policy_max_discount_001", "Global Discount Caps", "Never exceed segment discount caps listed in playbooks."),
        ("policy_blacklist_categories_001", "Blacklist Categories", "Exclude restricted product categories from discount campaigns."),
        ("policy_contact_frequency_001", "Communication Frequency Cap", "Do not send more than 2 outbound retention messages per week."),
        ("policy_refund_summary_001", "Refund Policy Summary", "Offers must not conflict with refund eligibility language."),
        ("policy_gdpr_preferences_001", "GDPR Contact Preferences", "Respect consent and opt-out status before contacting."),
        ("policy_channel_rules_001", "Channel Selection Rules", "Select channel based on consent, response history, and urgency."),
    ]
    for doc_id, title, content in policies:
        body = dedent(
            f"""
            # {title}

            ## Rule
            {content}

            ## Enforcement notes
            Strategy outputs must cite this policy when it materially constrains an intervention.
            """
        )
        docs.append(
            (
                f"{doc_id}.md",
                {
                    "doc_id": doc_id,
                    "type": "policy",
                },
                body,
            )
        )

    # 6 case studies
    case_studies = [
        ("case_study_high_value_001", "high_value_lapsed", "premium homeware", "+11% 30-day repurchase"),
        ("case_study_one_time_001", "one_time_buyers", "giftware", "+8% second-order conversion"),
        ("case_study_seasonal_001", "seasonal_only", "holiday decor", "+9% pre-season conversion"),
        ("case_study_declining_001", "declining_frequency", "kitchen accessories", "+7% order frequency"),
        ("case_study_new_001", "new_but_inactive", "stationery", "+6% repeat purchase"),
        ("case_study_vip_001", "vip_at_risk", "collectibles", "+10% retention over 60 days"),
    ]
    for doc_id, segment, category, outcome in case_studies:
        body = dedent(
            f"""
            # Case Study: {segment}

            ## Customer profile
            Segment: `{segment}` with dominant category `{category}`.

            ## Intervention
            Applied targeted recommendations, policy-safe discount, and channel-specific messaging.

            ## Outcome
            {outcome}.
            """
        )
        docs.append(
            (
                f"{doc_id}.md",
                {
                    "doc_id": doc_id,
                    "type": "case_study",
                    "segment": segment,
                },
                body,
            )
        )

    for filename, frontmatter, body in docs:
        write_doc(out_dir / filename, frontmatter, body)

    print(f"Wrote {len(docs)} mock playbook docs to {out_dir}")


if __name__ == "__main__":
    main()
