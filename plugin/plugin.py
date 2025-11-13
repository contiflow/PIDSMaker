# plugin.py
# Develop Plugin for PIDSMaker
# It is simple. 
# 1. Weights Plugin for LLM Analysis: Change the loss function's weights
#     1.1 Find the loss function and Find how to change the weights
#     1.2 Find the LLM API and Find how to use it 
#     1.3 Find the dataset and Find how to use it for LLM Analysis
# 2. Edge Plugin for LLM Analysis: Change the edge's connection 
#     2.1 

UNDERSTANDING_PROMPT = """
You will be provided with a time-ordered sequence of system log entries. Each entry is denoted as a system event in the format: subject,event_type,object. Your task is to perform a comprehensive analysis based on three distinct dimensions:
1. Temporal Analysis: Investigate the chronological order of events to identify sequential patterns between different events.
2. Contextual Analysis: Model the context by constructing a neighborhood graph centered on a subject or object.
3. Propagation Analysis: Track the propagation of system events from a subject or object to understand its evolutionary path."""


RELATIONSHIPS_TASK_DESCRIPTION_PROMPT = """
After the analysis, please provide potential causal relations between subjects or objects in descending order of confidence level (0-5). The output must be a json list: [{"subject": "", "object": "", "confidence level": %.2f}]""" 

NATURALNESS_TASK_DESCRIPTION_PROMPT = """
After the analysis, please assign scores to each of the three dimensions (1-5). The output must be a json format: {"temporal_score": %.2f, "contextual_score": %.2f, "propagation_score": %.2f}."""



