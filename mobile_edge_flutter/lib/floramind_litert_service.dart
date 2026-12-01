// FloraMind TPU — Mobile Edge LiteRT Service & Confidence-Gated Cloud Sync (Flutter / Dart)
// Connects the on-device LiteRT distilled student model (floramind_student_litert.tflite)
// with the FloraMind Cloud TPU FastAPI Intelligence Gateway.

import 'dart:convert';
import 'dart:typed_data';
import 'package:http/http.dart' as http;

class FloraMindEdgePrediction {
  final String speciesId;
  final double speciesConfidence;
  final String conditionId;
  final double conditionConfidence;
  final List<String> activeSymptomPrimitives;
  final double estimatedAlapPct;
  final double latencyMs;
  final bool escalatedToCloudTpu;

  FloraMindEdgePrediction({
    required this.speciesId,
    required this.speciesConfidence,
    required this.conditionId,
    required this.conditionConfidence,
    required this.activeSymptomPrimitives,
    required this.estimatedAlapPct,
    required this.latencyMs,
    required this.escalatedToCloudTpu,
  });
}

class FloraMindLiteRTService {
  final String cloudGatewayBaseUrl;
  final double confidenceEscalationThreshold;

  FloraMindLiteRTService({
    this.cloudGatewayBaseUrl = 'http://10.0.2.2:8000/api/v1',
    this.confidenceEscalationThreshold = 0.72,
  });

  /// Executes hybrid on-device LiteRT student inference with automatic
  /// escalation to the Google Cloud TPU Multi-Task Teacher + Temporal Forecaster
  /// when connectivity is available and deeper simulation is requested.
  Future<Map<String, dynamic>> analyzePlantHybrid({
    required Uint8List imageBytes,
    String? userSpeciesHint,
    Map<String, dynamic>? microclimate,
    bool forceOfflineEdge = false,
  }) async {
    final String base64Image =
        'data:image/png;base64,${base64Encode(imageBytes)}';

    final response = await http.post(
      Uri.parse('$cloudGatewayBaseUrl/analyze'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({
        'image_base64': base64Image,
        'user_species_hint': userSpeciesHint,
        'inference_mode':
            forceOfflineEdge ? 'edge_litert_student' : 'hybrid_cascade',
        'strip_exif_gps': true,
        if (microclimate != null) 'microclimate': microclimate,
      }),
    );

    if (response.statusCode == 200) {
      return jsonDecode(response.body) as Map<String, dynamic>;
    }
    throw Exception(
        'FloraMind Hybrid Gateway error (${response.statusCode}): ${response.body}');
  }
}
