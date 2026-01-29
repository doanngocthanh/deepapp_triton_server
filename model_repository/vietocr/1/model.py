import triton_python_backend_utils as pb_utils
import numpy as np
from PIL import Image
import io

try:
    from vietocr.tool.config import Cfg
    from vietocr.tool.predictor import Predictor
except ImportError:
    raise ImportError("Please install vietocr: pip install vietocr")


class TritonPythonModel:
    def initialize(self, args):
        """Load the model and initialize"""
        self.model_name = args["model_name"]
        
        # Initialize VietOCR model
        config = Cfg.get_default_config()
        # You can customize config here if needed
        # config['cnn']['pretrained'] = False
        # config['device'] = 'cuda:0'
        
        self.model = Predictor(config)
        
    def execute(self, requests):
        """Process inference requests"""
        responses = []
        
        for request in requests:
            # Get input tensor
            image_tensor = pb_utils.get_input_tensor_by_name(request, "image")
            
            # Process batch
            output_texts = []
            for image_data in image_tensor.as_numpy():
                try:
                    # Convert numpy array to PIL Image
                    image = Image.fromarray(image_data.astype('uint8'))
                    
                    # Run inference
                    text = self.model.predict(image)
                    output_texts.append(text.encode('utf-8'))
                    
                except Exception as e:
                    output_texts.append(str(e).encode('utf-8'))
            
            # Create output tensor
            output_tensor = pb_utils.Tensor(
                "text",
                np.array(output_texts, dtype=object)
            )
            
            response = pb_utils.InferenceResponse(
                output_tensors=[output_tensor]
            )
            responses.append(response)
        
        return responses
