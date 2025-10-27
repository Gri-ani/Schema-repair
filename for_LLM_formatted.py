import json

# # Load the data from file
with open("./jar2-main/data/bird/analyzed_query_paths3_allsq.json", "r") as f:
    data = json.load(f)

# # Reformat for better interpretability
# formatted_data = []
# for i, entry in enumerate(data, start=1):
#     query_info = {
#         "Query ID": i,
#         "Natural Language Query": entry.get("query", ""),
#         "Database": entry.get("db_id", ""),
#         "Tables Used": entry.get("optimized_paths", []),
#         "Edges to Validate": entry.get("edges_to_check", []),
#         "Possible Joins": entry.get("possible_joins_for_edges", {}),
#         "Subquery → Table.Column Mappings": entry.get("subquery_tables", {})
#     }
#     formatted_data.append(query_info)

# # Optional: print in a human-readable format
# for item in formatted_data:
#     print(f"\n Query {item['Query ID']}")
#     print(f" NLQ: {item['Natural Language Query']}")
#     print(f" Database: {item['Database']}")
#     print(f" Tables Used: {item['Tables Used']}")
#     print(f" Edges to Validate: {item['Edges to Validate']}")
#     print(f" Possible Joins:")
#     for edge, joins in item['Possible Joins'].items():
#         print(f"   - {edge}:")
#         for join in joins:
#             print(f"       ↳ {join}")
#     print(f" Subquery → Table.Column Mappings:")
#     for subq, mapping in item["Subquery → Table.Column Mappings"].items():
#         print(f"   - {subq}: {mapping}")

# # Optional: write back the formatted version as JSON for LLM input
# with open("formatted_for_llm.json", "w") as f:
#     json.dump(formatted_data, f, indent=4)
formatted_descriptions = []

for i, entry in enumerate(data, start=1):
    desc = []
    desc.append(f"🟦 Query {i}")
    desc.append(f"Question: {entry.get('query', 'N/A')}")
    desc.append(f"Database: {entry.get('db_id', 'N/A')}")
    
    # Tables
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
    
    formatted_descriptions.append("\n".join(desc))


for text in formatted_descriptions:
    print("\n" + text)
    print("\n" + "-"*80)


with open("formatted_for_llm.txt", "w", encoding="utf-8") as f:
    f.write("\n\n".join(formatted_descriptions))
