# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Supplier qualification, purchase requisitions, purchase orders and invoice controls."""

from random import Random

from .contracts import Add, Case, Increase, Input, Record, assignee, edit, serial


def records(rng: Random, case: Case) -> dict[str, Record]:
    item, price = rng.choice([("LED panel", 110), ("desk lamp", 60), ("projector", 475), ("easel", 45)])
    units = rng.randint(6, 24)
    return {
        "suppliers": dict(
            company=case.subject,
            representative=case.contact,
            region=rng.choice(["West", "Midwest", "South"]),
            engagement="active",
            rating="unrated",
            categories=["office supplies"],
            account_manager=case.directory["coordinator"],
            certificates=[],
            renewal=case.date,
            dispatch_email=case.contact.lower().replace(" ", ".") + "@" + case.subject.split()[0].lower() + ".example",
        ),
        "requisitions": dict(
            code=serial(rng, "REQ"),
            item=item,
            units=units,
            delivery_by=case.date,
            requester=case.directory["coordinator"],
            department="Operations",
            documents=[],
            priority="normal",
            cost_center="unassigned",
            budget_code=serial(rng, "CC"),
            stage="draft",
            reviewer="",
        ),
        "purchasing": dict(
            order=serial(rng, "PO"),
            vendor=case.subject,
            line_item=item,
            unit_price_usd=price,
            quantity=units,
            delivery="standard",
            destination="Main warehouse",
            status="draft",
            requirements=[],
            notification="",
            requisition="",
            buyer=case.directory["coordinator"],
        ),
        "invoices": dict(
            number=serial(rng, "BILL"),
            vendor=case.subject,
            amount_usd=price * units,
            balance_usd=price * units,
            tax_usd=0,
            paid_usd=0,
            status="pending",
            approver="",
            order_reference="",
            payment_term="net 30",
            checks=[],
        ),
    }


APPS = {
    "suppliers": (
        edit("mark_preferred_supplier", rating="preferred"),
        edit("assign_supplier_manager", account_manager=assignee("manager")),
        edit("request_insurance_certificate", certificates=Add("insurance requested")),
        edit("request_tax_form", certificates=Add("tax form requested")),
        edit("flag_supplier_review", rating="under review"),
        edit("add_equipment_category", categories=Add("equipment")),
        edit("suspend_supplier", engagement="suspended"),
    ),
    "requisitions": (
        edit("add_vendor_quote", documents=Add("Vendor quote")),
        edit("add_budget_breakdown", documents=Add("Budget breakdown")),
        edit("expedite_requisition", priority="urgent"),
        edit("charge_to_budget_code", cost_center=Input("budget_code")),
        edit("assign_requisition_reviewer", reviewer=assignee("manager")),
        edit("submit_requisition", stage="submitted"),
        edit("approve_requisition", {"stage": "submitted"}, stage="approved"),
        edit("withdraw_requisition", stage="withdrawn"),
    ),
    "purchasing": (
        edit("request_express_freight", delivery="express"),
        edit("require_goods_inspection", requirements=Add("Inspection on arrival")),
        edit("allow_partial_shipments", requirements=Add("Partial shipments accepted")),
        edit("link_requisition", requisition=Input("requisitions.code")),
        edit("set_dispatch_contact", notification=Input("suppliers.dispatch_email")),
        edit("assign_purchase_buyer", buyer=assignee("specialist")),
        edit("release_purchase_order", {"requisitions.stage": "approved"}, status="issued"),
        edit("record_goods_receipt", {"status": "issued"}, status="received", received_by=assignee("specialist")),
        edit("void_purchase_order", status="void"),
    ),
    "invoices": (
        edit("match_invoice_to_order", order_reference=Input("purchasing.order")),
        edit("flag_duplicate_check", checks=Add("Duplicate screening")),
        edit("route_invoice_for_approval", approver=assignee("finance_contact")),
        edit("set_net_sixty_terms", payment_term="net 60"),
        edit("request_tax_check", checks=Add("Tax verification")),
        edit("hold_invoice", status="on hold"),
        edit("dispute_invoice", {"status": "on hold"}, status="disputed"),
        edit("authorize_invoice", {"purchasing.status": "received"}, status="approved"),
        edit("settle_invoice", {"status": "approved"}, status="paid", paid_usd=Increase("balance_usd"), balance_usd=0),
    ),
}
PLANS = {
    "purchase_preparation": (
        (
            "mark_preferred_supplier assign_supplier_manager request_insurance_certificate request_tax_form "
            "add_equipment_category"
        ),
        (
            "add_vendor_quote add_budget_breakdown expedite_requisition charge_to_budget_code "
            "assign_requisition_reviewer submit_requisition"
        ),
        (
            "request_express_freight require_goods_inspection allow_partial_shipments link_requisition "
            "set_dispatch_contact assign_purchase_buyer"
        ),
        "match_invoice_to_order flag_duplicate_check route_invoice_for_approval set_net_sixty_terms request_tax_check",
    ),
    "procurement_hold": (
        "flag_supplier_review suspend_supplier request_tax_form+flag_supplier_review",
        "withdraw_requisition assign_requisition_reviewer",
        "void_purchase_order require_goods_inspection",
        "hold_invoice hold_invoice+dispute_invoice hold_invoice+request_tax_check",
    ),
    "goods_receipt": (
        "submit_requisition+approve_requisition add_vendor_quote+submit_requisition+approve_requisition",
        "release_purchase_order+record_goods_receipt link_requisition+release_purchase_order+record_goods_receipt",
        (
            "match_invoice_to_order+authorize_invoice authorize_invoice+settle_invoice "
            "match_invoice_to_order+authorize_invoice+settle_invoice"
        ),
        "mark_preferred_supplier add_equipment_category",
    ),
}
