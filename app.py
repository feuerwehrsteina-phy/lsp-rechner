from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import math
import datetime
import logging
import os
from logging.handlers import RotatingFileHandler

app = Flask(__name__)
CORS(app)

# Ensure the log directory exists
log_dir = os.path.join(os.path.dirname(__file__), '../database')
os.makedirs(log_dir, exist_ok=True)

# Define the log file path
LOG_FILE_PATH = os.path.join(log_dir, 'requests.log')

# Clear the log file on each startup
if os.path.exists(LOG_FILE_PATH):
    with open(LOG_FILE_PATH, 'w') as f:
        f.truncate(0)

# Set up logging with a FileHandler
log_formatter = logging.Formatter('%(asctime)s - %(message)s')
my_handler = RotatingFileHandler(LOG_FILE_PATH, maxBytes=10*1024*1024, backupCount=5)
my_handler.setFormatter(log_formatter)
my_handler.setLevel(logging.INFO)

app.logger.setLevel(logging.INFO)
app.logger.addHandler(my_handler)

def get_track_coordinates(distance_on_track):
    # Track dimensions for a standard 400m track
    straight_len = 84.39 # Length of each straight (approx)
    curve_radius_inner = 36.5 # Inner radius of the curve (approx)
    lane_width = 1.22 # Standard lane width
    
    # For the purpose of the map, let's assume a single track line
    # and adjust the effective straight and radius to get accurate 400m circumference
    
    # Recalculate radius to ensure a 400m track for the center line
    # 2 * straight_len + 2 * pi * radius = 400
    # 2 * 84.39 + 2 * pi * radius = 400
    # 168.78 + 2 * pi * radius = 400
    # 2 * pi * radius = 231.22
    # radius = 231.22 / (2 * math.pi) = 36.80
    # Let's use these approximated values that sum up to roughly 400m
    center_line_radius = 36.8
    effective_straight_len = 84.4 # From user data, SVG width is 200m which means two straights of 100m

    # Adjust for SVG dimensions: 200m width, 120m height
    # The track would be 2 * center_line_radius + effective_straight_len wide
    # And 2 * center_line_radius high
    
    # We want X limits from -100 to 100 and Y limits from -60 to 60.
    # Total X span = 200, Total Y span = 120. This matches the SVG background
    
    # Coordinate system: (0,0) is center of the track
    x, y = 0, 0
    d = distance_on_track % 400 # Normalize to one lap

    # Start at bottom-left of first curve (relative to center of track)
    # We'll orient the track such that (0,0) is the center, X goes left/right, Y goes up/down
    # First straight (bottom, from -straight_len/2 to straight_len/2)
    if d <= effective_straight_len:
        x = d - effective_straight_len / 2
        y = -center_line_radius
    # First curve (right side, from bottom to top)
    elif d <= effective_straight_len + math.pi * center_line_radius:
        curve_dist = d - effective_straight_len
        angle = curve_dist / center_line_radius - math.pi / 2 # -pi/2 to pi/2
        x = effective_straight_len / 2 + center_line_radius * math.cos(angle)
        y = center_line_radius * math.sin(angle)
    # Second straight (top, from straight_len/2 to -straight_len/2)
    elif d <= 2 * effective_straight_len + math.pi * center_line_radius:
        straight_dist = d - (effective_straight_len + math.pi * center_line_radius)
        x = effective_straight_len / 2 - straight_dist
        y = center_line_radius
    # Second curve (left side, from top to bottom)
    else:
        curve_dist = d - (2 * effective_straight_len + math.pi * center_line_radius)
        angle = math.pi / 2 + curve_dist / center_line_radius # pi/2 to 3pi/2
        x = -effective_straight_len / 2 + center_line_radius * math.cos(angle)
        y = center_line_radius * math.sin(angle)

    return {'x': x, 'y': y}

def optimize_distances(participants, total_distance):
    active_runners = [p for p in participants if p.get('regressionEquation') and p['regressionEquation'].get('A') != 0]
    if not active_runners:
        for p in participants:
            p['distanz'] = 0
        return participants
    
    try:
        sum_inv_2A = sum(1 / (2 * r['regressionEquation']['A']) for r in active_runners)
        sum_B_div_2A = sum(r['regressionEquation']['B'] / (2 * r['regressionEquation']['A']) for r in active_runners)

        if sum_inv_2A == 0:
            for p in active_runners:
                p['distanz'] = total_distance / len(active_runners)
            return participants

        lambda_val = (total_distance + sum_B_div_2A) / sum_inv_2A

        for p in participants:
            if p in active_runners:
                A = p['regressionEquation']['A']
                B = p['regressionEquation']['B']
                dist = (lambda_val - B) / (2 * A)
                p['distanz'] = max(0, dist)
            else:
                p['distanz'] = 0
        
        current_total_dist = sum(p['distanz'] for p in participants)
        if current_total_dist < total_distance:
            remaining_distance = total_distance - current_total_dist
            runners_to_redistribute = [p for p in participants if p['distanz'] > 0]
            if runners_to_redistribute:
                for r in runners_to_redistribute:
                    r['distanz'] += remaining_distance / len(runners_to_redistribute)

    except (ZeroDivisionError, ValueError):
        # Fallback if optimization fails
        for i, p in enumerate(participants):
            p['distanz'] = total_distance / len(participants) if len(participants) > 0 else 0

    return participants


@app.route('/calculate', methods=['POST'])
def calculate():
    log_request(request)
    data = request.json
    participants_data = data.get('participants', [])
    participants = [p.copy() for p in participants_data]

    total_weite = 0
    for p in participants:
        p['m90'] = p.get('m100', 0) - p.get('m10', 0)
        p['m260'] = p.get('m270', 0) - p.get('m10', 0)
        
        x1, y1_prime = 90, p['m90'] / 90 if p['m90'] != 0 else 0
        x2, y2_prime = 260, p['m260'] / 260 if p['m260'] != 0 else 0

        if x1 != 0 and x2 != 0 and (x2 - x1) != 0 and y1_prime != 0 and y2_prime != 0:
            A = (y2_prime - y1_prime) / (x2 - x1)
            B = y1_prime - (A * x1)
            p['regressionEquation'] = {'A': A, 'B': B}
            p['totalTime'] = (A * 270**2) + (B * 270)
        else:
            p['regressionEquation'] = None
            p['totalTime'] = float('inf')
        
        total_weite += p.get('weite', 0)

    participants = optimize_distances(participants, 1500)
    
    runners_with_distance = sorted([p for p in participants if p.get('distanz', 0) > 0], key=lambda p: p['id'])
    first_runner_id = runners_with_distance[0]['id'] if runners_with_distance else -1

    for p in participants:
        if p.get('regressionEquation'):
            A = p['regressionEquation']['A']
            B = p['regressionEquation']['B']
            dist = p.get('distanz', 0)
            
            if p['id'] == first_runner_id:
                effective_dist = max(0, dist - 10)
                p['zeitFuerDistanz'] = p.get('m10', 0) + (A * effective_dist**2 + B * effective_dist)
            else:
                p['zeitFuerDistanz'] = (A * dist**2) + (B * dist)
        else:
            p['zeitFuerDistanz'] = 0

    sorted_for_rank = sorted(participants, key=lambda p: p['totalTime'])
    for rank, p_sorted in enumerate(sorted_for_rank, 1):
        for p_orig in participants:
            if p_orig['id'] == p_sorted['id']:
                p_orig['zeitnahmeRank'] = rank
                break

    # New: Calculate coordinates for starting positions
    # First, sort participants by their assigned distance for correct accumulated distance calculation
    sorted_for_coords = sorted(participants, key=lambda p: p.get('distanz', 0))
    accumulated_distance = 0
    for p in sorted_for_coords:
        p['start_position_coords'] = get_track_coordinates(accumulated_distance)
        accumulated_distance += p.get('distanz', 0)

    if total_weite < 55: kugelstossen_punktzahl = 0
    elif total_weite <= 59: kugelstossen_punktzahl = 1
    elif total_weite <= 64: kugelstossen_punktzahl = 2
    elif total_weite <= 70: kugelstossen_punktzahl = 3
    else: kugelstossen_punktzahl = 4
        
    response_data = {
        "participants": participants,
        "kugelstossenPunktzahl": kugelstossen_punktzahl,
        "totalWeite": total_weite
    }

    return jsonify(response_data)

def log_request(request):
    app.logger.info(f"IP: {request.remote_addr} - Data: {request.json}")

if __name__ == '__main__':
    app.run(debug=False, port=5000)

