import json
from groq import Groq

# ========================================================================
# SYSTEM PROMPT 
# ========================================================================
#2. Evaluate what should be the intended relationship between the entities.
SYSTEM_PROMPT = """
You are an expert in database reasoning and schema understanding.

Your task: determine if a given natural language query can be correctly answered
using the provided database information — by checking that all the information required to answer the query
(i.e relevant columns and tables based on columns/tables mapped by sub-queries) and not only syntactically
valid joins exist, but that the relationships truly reflect the query's meaning.

Follow these steps:
1. See what is the query actually asking 

2. Based on the sub-query to column mappings Check if all tables and columns required by the query are present.
3. Evaluate whether any of the provided join relationships are semantically valid as per the query.
4. Verify if these joins would produce the *correct* results for the query intent.
5. If a valid relationship is missing, identify what linking column or foreign key
   could make the query correctly answerable.
6. Decide whether the query is **Answerable** or **Not Answerable**.
7. Return structured JSON output with your reasoning.

Output format:
{
  "query": "<query>",
  "is_answerable": true or false,
  "reason": "short explanation",
  "missing_columns_or_relationships": ["list of suggestions if any"]
}


ONE-SHOT EXAMPLE
=================
Example 1
=================
Input
Question: Which doctor is assigned to which patient?
Database: hospital_system
Tables involved: doctor, patient.
Relationships (edges) to validate: doctor → patient.
Possible join conditions:
  • Between doctor and patient:
     - doctor.department_id ↔ patient.department_id (similarity=0.78, uniqueness=1.00)
     - doctor.name ↔ patient.name (similarity=0.22, uniqueness=0.89)
Subquery → Table.Column mappings:
  • *doctor_name* maps to table: doctor and its columns: name, specialization
  • *patient_name* maps to table: patient and its columns: name, ailment

 Expected Output
{
  "query": "Which doctor is assigned to which patient?",
  "is_answerable": false,
  "reason": "Although both tables share a department_id, that does not directly represent a doctor-patient assignment. A linking column such as 'assigned_doctor_id' or a mapping table 'appointment' is required.",
  "missing_columns_or_relationships": ["assigned_doctor_id", "appointment.doctor_id ↔ appointment.patient_id"]
}


==============
Example 2
==============
Question: List all patients and doctors who belong to the same department.
Database: hospital_system
Tables involved: doctor, patient.
Relationships (edges) to validate: doctor → patient.
Possible join conditions:
  • Between doctor and patient:
     - doctor.department_id ↔ patient.department_id (similarity=0.78, uniqueness=1.00)
     - doctor.name ↔ patient.name (similarity=0.22, uniqueness=0.89)
Subquery → Table.Column mappings:
  • *doctor_info* maps to table: doctor and its columns: name, department_id, specialization
  • *patient_info* maps to table: patient and its columns: name, department_id, ailment

Expected output
{
  "query": "List all patients and doctors who belong to the same department.",
  "is_answerable": true,
  "reason": "The join on department_id correctly captures the relationship between doctors and patients in the same department. No additional linking table or column is needed.",
  "used_join_condition": "doctor.department_id ↔ patient.department_id"
}


=================
Example 3
=================

Question: Which customer received which delivery?
Database: retail_system
Tables involved: customer, order.
Relationships (edges) to validate: customer → order.
Possible join conditions:
  • Between customer and order:
     - customer.customer_id ↔ order.customer_id (similarity=1.00, uniqueness=1.00)
     - customer.name ↔ order.recipient_name (similarity=0.55, uniqueness=0.78)
Subquery → Table.Column mappings:
  • *customer_name* maps to table: customer and its columns: name, contact
  • *delivery_info* maps to table: order and its columns: order_id, recipient_name

  Expected output
{
  "query": "Which customer received which delivery?",
  "is_answerable": false,
  "reason": "While customer and order tables can be joined via customer_id, the query requires delivery-specific details that are not stored here. A delivery table or delivery_id linking both entities is needed to represent which order was actually delivered.",
  "missing_columns_or_relationships": ["delivery table", "order.delivery_id ↔ delivery.delivery_id"]
}

"""

# ========================================================================
#  FUNCTION / LLM-friendly description
# ========================================================================

def convert_to_llm_format(entry, i):
    desc = []
    desc.append(f"🟦 Query {i}")
    desc.append(f"Question: {entry.get('query', 'N/A')}")
    desc.append(f"Database: {entry.get('db_id', 'N/A')}")

    tables = entry.get("optimized_paths", [])
    if tables:
        table_list = ", ".join(
            [t if isinstance(t, str) else " → ".join(t) for t in tables]
        )
        desc.append(f"Tables involved: {table_list}.")
    else:
        desc.append("No tables identified.")

    edges = entry.get("edges_to_check", [])
    if edges:
        edge_list = []
        for e in edges:
            if isinstance(e, list):
                inner_edges = [" → ".join(edge) if isinstance(edge, list) else str(edge) for edge in e]
                edge_list.append(", ".join(inner_edges))
            else:
                edge_list.append(str(e))
        desc.append(f"Relationships (edges) to validate: {', '.join(edge_list)}.")

 
    joins = entry.get("possible_joins_for_edges", {})
    if joins:
        desc.append("Possible join conditions:")
        for edge, join_options in joins.items():
            desc.append(f"  • Between {edge.replace('-', ' and ')}:")
            for j in join_options:
                t1 = j.get("table1_column")
                t2 = j.get("table2_column")
                jaccard = j.get("jaccard")
                uniqueness = j.get("uniqueness")
                desc.append(f"     - {t1} ↔ {t2} (similarity={jaccard:.2f}, uniqueness={uniqueness:.2f})")
    else:
        desc.append("No specific join conditions found.")

    subs = entry.get("subquery_tables", {})
    if subs:
        desc.append("Subquery → Table.Column mappings:")
        for sub, table_cols in subs.items():
            for table, cols in table_cols.items():
                desc.append(f"  • *{sub}* maps to  table: {table} and its columns {', '.join(cols)}")
    else:
        desc.append("No subquery mappings found.")

    return "\n".join(desc)

# ========================================================================
#  READ DATA AND PREPARE INPUTS
# ========================================================================

with open("./jar2-main/data/bird/analyzed_query_paths3_allsq.json", "r") as f:
    data = json.load(f)

formatted_descriptions = [
    convert_to_llm_format(entry, i)
    for i, entry in enumerate(data, start=1)
]

with open("formatted_for_llm.txt", "w", encoding="utf-8") as f:
    f.write("\n\n".join(formatted_descriptions))

# ========================================================================
Api - calls 
# ========================================================================

client = api key
results = []

for i, desc in enumerate(formatted_descriptions, start=1):
    print(f"\n\n=====  Query {i} Analysis =====\n")
    if(i>10):
        continue

    completion = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": desc}
        ],
        temperature=0,
        max_completion_tokens=8192,
        top_p=1,
        # reasoning_effort="high",
        stream=False,
        stop=None
    )

    output = completion.choices[0].message.content
    print(output)
    results.append({"query_number": i, "response": output})


with open("llm_analysis.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
