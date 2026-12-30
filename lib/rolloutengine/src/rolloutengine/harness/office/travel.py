# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Conference trips. A stay, flight, airport pickup and conference pass share a traveler."""

from random import Random

from .contracts import Add, Case, Increase, Input, Record, assignee, edit, serial


def records(rng: Random, case: Case) -> dict[str, Record]:
    city, airport, hotel, hall, second = rng.choice(
        [
            ("Chicago", "ORD", "Lakeway Hotel", "Orchard Hall", "Midway Suites"),
            ("San Diego", "SAN", "Sunset Inn", "Harbor Center", "Palm Court"),
            ("Boston", "BOS", "Beacon Lodge", "North Pier", "Kendall Inn"),
            ("Austin", "AUS", "Juniper Hotel", "Meadow Hall", "Pecan Lodge"),
        ]
    )
    room = rng.randint(201, 219)
    fare = rng.randrange(225, 680)
    flight = serial(rng, "SK")
    return {
        "hotel": dict(
            property=hotel,
            city=city,
            check_in=case.date,
            nights=3,
            status="booked",
            room=str(room),
            quiet_room=str(room + 200),
            step_free_room=str(room - 100),
            rate_usd=189,
            deposit_usd=100,
            refunded_usd=0,
            bill_to=case.contact,
            extras=[],
            arrival="afternoon",
            alternate_property=second,
        ),
        "flights": dict(
            airline="Skylark",
            destination=airport,
            flight=flight,
            date=case.date,
            arrival="15:20",
            status="ticketed",
            seat="16B",
            aisle_seat="17C",
            window_seat="21A",
            allowance="cabin",
            services=[],
            fare_usd=fare,
            voucher_usd=0,
            passenger=case.contact,
            frequent_flyer=serial(rng, "FF"),
            linked_account="",
        ),
        "rides": dict(
            pickup=airport,
            destination=hotel,
            dispatch="reserved",
            pickup_time="16:00",
            driver=rng.choice(["Mira Wells", "Al Chen", "Wes Kim"]),
            car="sedan",
            flight_tracking="",
            passengers=[case.contact],
            receipt_to=case.contact,
            options=[],
            venue=hall,
        ),
        "registration": dict(
            event=case.subject,
            venue=hall,
            attendee=case.contact,
            format="onsite",
            access="standard",
            badge="pending",
            sessions=["Keynote"],
            meal="regular",
            invoice_to=case.contact,
            requests=[],
        ),
    }


APPS = {
    "hotel": (
        edit("change_room", {"status": "booked"}, room=Input("quiet_room", ("quiet_room", "step_free_room"))),
        edit("reserve_accessible_room", {"status": "booked"}, room=Input("step_free_room"), extras=Add("accessible")),
        edit("bill_stay_to", bill_to=assignee("finance_contact")),
        edit("guarantee_late_arrival", arrival="late guaranteed"),
        edit("include_breakfast", extras=Add("breakfast")),
        edit("arrange_late_checkout", extras=Add("late checkout")),
        edit("switch_hotel", property=Input("alternate_property"), room="unassigned"),
        edit("cancel_stay", {"status": "booked"}, status="cancelled", room="released"),
        edit("return_deposit", {"status": "cancelled"}, refunded_usd=Increase("deposit_usd"), deposit_usd=0),
    ),
    "flights": (
        edit("select_seat", seat=Input("aisle_seat", ("window_seat", "aisle_seat"))),
        edit("reserve_window_seat", seat=Input("window_seat")),
        edit("check_bag", allowance="one checked bag"),
        edit("book_airport_assistance", services=Add("wheelchair")),
        edit("attach_mileage_account", linked_account=Input("frequent_flyer")),
        edit("request_vegetarian_flight_meal", services=Add("vegetarian meal")),
        edit("cancel_flight", {"status": "ticketed"}, status="cancelled", seat="released"),
        edit("convert_fare_to_credit", {"status": "cancelled"}, voucher_usd=Increase("fare_usd"), fare_usd=0),
    ),
    "rides": (
        edit("track_inbound_flight", flight_tracking=Input("flights.flight")),
        edit("route_to_conference_venue", destination=Input("venue")),
        edit("redirect_to_new_hotel", {"hotel.room": "unassigned"}, destination=Input("hotel.property")),
        edit("order_accessible_van", car="lift van"),
        edit("add_ride_companion", passengers=Add(assignee("coordinator"))),
        edit("send_ride_receipt", receipt_to=assignee("finance_contact")),
        edit("request_meet_and_greet", options=Add("arrivals sign")),
        edit("reserve_luggage_space", options=Add("extra luggage")),
        edit("cancel_pickup", dispatch="cancelled", driver="released"),
    ),
    "registration": (
        edit("register_for_workshop", sessions=Add("Design lab")),
        edit("reserve_front_row", requests=Add("front row")),
        edit("upgrade_conference_pass", access="all sessions"),
        edit("issue_badge", badge="printed"),
        edit("order_vegetarian_lunch", meal="vegetarian"),
        edit("redirect_pass_invoice", invoice_to=assignee("finance_contact")),
        edit("switch_to_virtual_pass", format="online", badge="not needed"),
        edit("transfer_pass", attendee=assignee("backup"), badge="reissue"),
        edit("withdraw_registration", format="withdrawn", badge="void"),
    ),
}

# Each line is a set of compatible requests for a single travel situation.
# A plus sign denotes a sequence whose later steps depend on the earlier ones.
PLANS = {
    "conference_trip": (
        "change_room bill_stay_to guarantee_late_arrival include_breakfast arrange_late_checkout",
        "select_seat reserve_window_seat check_bag attach_mileage_account request_vegetarian_flight_meal",
        (
            "track_inbound_flight route_to_conference_venue add_ride_companion send_ride_receipt "
            "request_meet_and_greet reserve_luggage_space"
        ),
        "register_for_workshop upgrade_conference_pass issue_badge order_vegetarian_lunch redirect_pass_invoice",
    ),
    "accessible_travel": (
        (
            "reserve_accessible_room reserve_accessible_room+include_breakfast "
            "reserve_accessible_room+arrange_late_checkout"
        ),
        "book_airport_assistance book_airport_assistance+select_seat check_bag",
        "order_accessible_van order_accessible_van+add_ride_companion request_meet_and_greet",
        "reserve_front_row reserve_front_row+issue_badge upgrade_conference_pass",
    ),
    "trip_cancellation": (
        "cancel_stay cancel_stay+return_deposit",
        "cancel_flight cancel_flight+convert_fare_to_credit",
        "cancel_pickup",
        "withdraw_registration switch_to_virtual_pass transfer_pass",
    ),
    "hotel_relocation": (
        "switch_hotel+redirect_to_new_hotel switch_hotel+redirect_to_new_hotel+guarantee_late_arrival",
        "attach_mileage_account check_bag request_vegetarian_flight_meal",
        "track_inbound_flight request_meet_and_greet",
        "issue_badge order_vegetarian_lunch",
    ),
}
