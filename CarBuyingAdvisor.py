#=============================================================================
# Car Buying Advisor -- A LangGraph Learning Project
# =============================================================================
#
# This project demonstrates how to build a multi-step decision-making system
# using LangGraph by creating an intelligent car recommendation assistant.
#
# WHAT THIS DOES:
# A user provides their budget, needs (e.g. family, mileage, comfort),
# and usage (city driving, long trips, mixed usage).
#
# The system:
# 1. Identifies suitable car types and shortlisted cars
# 2. Analyzes running costs for each car
# 3. Evaluates resale value and safety
# 4. Decides whether the user should go for a budget or premium option
# 5. Recommends the best car strictly from the shortlisted list
#
# LANGGRAPH CONCEPTS COVERED:
# 1. State Management (TypedDict) -- structured car data flows through nodes
# 2. Nodes -- each function performs a specific task (matching, cost analysis, etc.)
# 3. Sequential Flow -- each node builds on previous outputs
# 4. Data Validation -- ensuring LLM outputs are parsed and usable
# 5. Decision Making -- selecting the best car based on constraints
# 6. Controlled LLM Behavior -- preventing hallucination using strict prompts
#
# GRAPH STRUCTURE:
#
#   START
#     |
#   match_cars_to_needs
#     |
#     +---> compare_running_costs---------+
#     |                                   |---> descision_maker
#     +---> check_resale_and_safety ------+           |
#                                               (conditional)
#                                               /          \
#                                           budget?     premium?
#                                           /               |
#                       budget_car_recommendation   premium_car_recommendation
#                                   |                               |
#                                 END                               END
#  
#
# HOW TO RUN:
#   python CarBuyingAdvisor.py
#
# DEPENDENCIES:
#   langgraph, langchain-openai, python-dotenv
#
# =============================================================================

import sys
import operator
import json
from typing import Annotated

from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

sys.stdout.reconfigure(encoding="utf-8")
load_dotenv()


class CarBuyingAdvisorState(BaseModel):
    budget: int
    needs: str
    usage: str
    car_types: list[str]
    shortlisted_cars: list[str]
    running_costs: list[str]
    resale_safety: list[str]
    recommendation_type: str
    final_output: Annotated[list[str], operator.add]


llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)


def match_cars_to_needs(state: CarBuyingAdvisorState) -> dict:
    response = llm.invoke(
        f"You are an automobile expert.  "
        f"Suggest 3 car types and 10 best cars that would meet their needs which is -> {state.needs} and budget of Rupees {state.budget} and usage pattern {state.usage}."
        f"Output format - TYPES: ...., CARS: .... "
        f"If you don't find any car that matches the needs and budget, say 'No cars found' and leave the output blank."
    )
    result = response.content.strip()
    car_types = []
    cars = []

    for line in result.split("\n"):
        line = line.strip()

        if line.startswith("TYPES:"):
            car_types = [
                x.strip() for x in line.replace("TYPES:", "").split(",") if x.strip()
            ]

        elif line.startswith("CARS:"):
            cars = [
                x.strip() for x in line.replace("CARS:", "").split(",") if x.strip()
            ]

    return {
        "car_types": car_types,
        "shortlisted_cars": cars
    }


def compare_running_costs(state: CarBuyingAdvisorState) -> dict:
    response = llm.invoke(
        f"You are a car cost expert."
        f"Compare the running costs of the suggested cars. cars: {state.shortlisted_cars}."
        f"Output format - For each car, give: Car: <car_name> - Mileage: <mileage> - Maintenance: <maintenance> - Fuel: <fuel>"
        f"Keep each car in one line."
    )

    return {
        "running_costs": [f"[compare_running_costs] {response.content}"],
        
    }
    


def check_resale_and_safety(state: CarBuyingAdvisorState) -> dict:
    response = llm.invoke(
        f"You are a car safety expert."
        f"For the suggested cars: {state.shortlisted_cars}, check their resale value and safety ratings."
        f"Output format - For each car, give: Car: <car_name> - Resale Value: <resale_value> - Safety Rating: <safety_rating> - Reason."
        f"Keep each car in one line."
    )

    return {
        "resale_safety": [f"[check_resale_and_safety] {response.content}"],
        
    }




def decision_maker(state: CarBuyingAdvisorState ) -> dict:
    response = llm.invoke(
        f"You are a car buying advisor. The user has a budget of Rupees {state.budget} and cosider running cost: {state.running_costs} and resale/safety: {state.resale_safety}."
        f"Decide: which car best fits the user's needs - budget OR premium car?"
        f"Reply STRICTLY in only one word.: (budget/premium) "
        f"and then Provide reason in 1-2 lines after the decision. like 'budget - The user has a limited budget and the running costs of premium cars are high.'"
    )

    decision = response.content.strip().lower()
    return {
        "recommendation_type": decision,
        "final_output": [f"[decision_maker] Selected type: {decision}"]
    }


def budget_car_recommendation(state: CarBuyingAdvisorState) -> dict:
    response = llm.invoke(
        f"You are a car buying advisor for Indian market which will help the user to buy a budget car from the list of shortlisted cars. state.car_types: {state.car_types}, shortlisted cars: {state.shortlisted_cars}."
        f"DO NOT suggest any car outside this list. {state.shortlisted_cars} Do not suggest random car or invent car name. Only suggest from the list provided. If the list is blank, say that no cars are available as per the user's needs and budget."
        f"Recomend a budget car strictly from the {state.shortlisted_cars} for the user based on their budget of Rupees {state.budget} and and cosider running cost: {state.running_costs} and resale/safety: {state.resale_safety}."
        f"if a valid car is found from {state.shortlisted_cars} , then Reply STRICTLY in only one/two word which will be the name of the car. e.g. Hyundai Creta, Maruti Swift, Tata Nexon, etc."
        f"If the budget state.budget is less that the minimum price of the shortlisted cars, then say 'No budget car available' and leave the output as - 'No car available for this budget'"
        
    )

    recommendedCar = response.content.strip().lower()
    return {
        "final_output": [f"[budget_car_recommendation] Recommended car: {recommendedCar}"]
    }
        
    

def premium_car_recommendation(state: CarBuyingAdvisorState) -> dict:
    response = llm.invoke(
        f"You are a car buying advisor for Indian market which will help the user to buy a premium car from the list of shortlisted cars. state.car_types: {state.car_types}, shortlisted cars: {state.shortlisted_cars}."
        f"DO NOT suggest any car outside this list. {state.shortlisted_cars}. Do not suggest random car or invent car name. Only suggest from the list provided. If the list is blank, say that no cars are available as per the user's needs and budget."
        f"Recomend the best premium car strictly from the {state.shortlisted_cars} for the user based on their budget of Rupees {state.budget} and and cosider running cost: {state.running_costs} and resale/safety: {state.resale_safety}."
        f"if a valid car is found from {state.shortlisted_cars} , then Reply STRICTLY in only one/two word which will be the name of the car. e.g. BMW X3, Mercedes-Benz E-Class, Audi A4, etc."
        f"Reply STRICTLY in only one/two word which will be the name of the car. e.g. BMW X3, Mercedes-Benz E-Class, Audi A4, etc."
        
    )

    recommendedCar = response.content.strip().lower()
    return {
        "final_output": [f"[premium_car_recommendation] Recommended car: {recommendedCar}"]
    }


def route_after_decision(state: CarBuyingAdvisorState) -> str:
    if state.recommendation_type=="premium":
        return "premium"
    else:
        return "budget"


graph = StateGraph(CarBuyingAdvisorState)

graph.add_node("match_cars_to_needs", match_cars_to_needs)
graph.add_node("compare_running_costs", compare_running_costs)
graph.add_node("check_resale_and_safety", check_resale_and_safety)
graph.add_node("decision_maker", decision_maker)
graph.add_node("budget_car_recommendation", budget_car_recommendation)
graph.add_node("premium_car_recommendation", premium_car_recommendation)

graph.add_edge(START, "match_cars_to_needs")
#parallel Fan out
graph.add_edge("match_cars_to_needs", "compare_running_costs") 
graph.add_edge("match_cars_to_needs", "check_resale_and_safety")

#Fan In to decision maker
graph.add_edge("compare_running_costs", "decision_maker")
graph.add_edge("check_resale_and_safety", "decision_maker")


graph.add_conditional_edges(
    "decision_maker",
    route_after_decision,
    {
        "budget": "budget_car_recommendation",
        "premium": "premium_car_recommendation",
    }
)

graph.add_edge("budget_car_recommendation", END)
graph.add_edge("premium_car_recommendation", END)

app = graph.compile()


def run_car_advisor(budget: str, needs: str, usage: str) -> dict:
    print("=" * 60)
    print("CAR BUYING ADVISOR")
    print("=" * 60)
    print(f"Budget : ₹{budget}")
    print(f"Needs  : {needs}")
    print(f"Usage  : {usage}")
    print("=" * 60)

    result = app.invoke({
        "budget": budget,
        "needs": needs,
        "usage": usage,
        "car_types": [],
        "shortlisted_cars": [],
        "running_costs": [],
        "resale_safety": [],
        "recommendation_type": "",
        "final_output": []
    })

    print("\n" + "=" * 60)
    print("FINAL RECOMMENDATION")
    print("=" * 60)

    for output in result["final_output"]:
        print(f"\n👉 {output}")

    print("\n" + "-" * 60)
    print(" INTERMEDIATE INSIGHTS")
    print("-" * 60)

    print(f"Car Types Considered: {result['car_types']}")
    print(f"Shortlisted Cars: {result['shortlisted_cars']}")

    print("\nRunning Cost Analysis:")
    for item in result["running_costs"]:
        print(f"  - {item}")

    print("\nResale & Safety Analysis:")
    for item in result["resale_safety"]:
        print(f"  - {item}")

    print("\n" + "=" * 60)

    return result


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print(" SMART CAR ADVISOR")
    print("=" * 60)
    print("\nTell me your requirements and I’ll recommend the best car.")
    print("Type 'quit','exit' or 'q' anytime to exit.\n")

    while True:
        budget_input = input("Enter your budget (₹): ").strip()

        if budget_input.lower() in ("quit", "exit", "q"):
            print("\nGood luck with your car purchase! 🚗\n")
            break

        if not budget_input.isdigit():
            print("Please enter a valid number.\n")
            continue

        needs = input("What are your needs? (e.g., family, comfort) > ").strip()
        usage = input("Usage? (city/highway/mixed) > ").strip()

        if not needs or not usage:
            print("Please provide valid inputs.\n")
            continue

        run_car_advisor(int(budget_input), needs, usage)
        print("\n")
